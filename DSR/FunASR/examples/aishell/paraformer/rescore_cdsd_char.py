#!/usr/bin/env python3
"""Export Paraformer character candidates and evaluate confidence-gated rescoring."""

import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import sys
import time


RECIPE = Path(__file__).resolve().parent
DATA = RECIPE.parents[2] / "data/cdsd_10h_xiuzheng/data"
BASELINE = (
    RECIPE / "exp_10h_xiuzheng"
    / "baseline_paraformer_sanm_50e_16d_2048_256_zh_char_exp"
)
WEIGHTS = (0.1, 0.25, 0.5, 1.0)
MARGINS = (0.5, 1.0, 2.0, None)


def normalize_text(text):
    for symbol in ("</s>", "<s>", "@@", "@", "<unk>", " "):
        text = text.replace(symbol, "")
    return text.lower()


def read_text(path, normalize=False):
    with path.open(encoding="utf-8") as stream:
        records = {}
        for line in stream:
            key, *parts = line.rstrip("\n").split(maxsplit=1)
            text = parts[0] if parts else ""
            if normalize:
                text = normalize_text(text)
            if key in records:
                raise ValueError(f"Duplicate utterance {key} in {path}")
            records[key] = text
    return records


def export_candidates(args):
    from funasr.auto.auto_model import AutoModel
    from omegaconf import OmegaConf

    config = OmegaConf.to_container(OmegaConf.load(args.baseline / "config.yaml"), resolve=True)
    config.update(
        init_param=str(args.baseline / "model.pt.avg10"),
        device="cuda",
        ncpu=1,
        disable_log=True,
        disable_pbar=True,
        disable_update=True,
        batch_size=32,
    )
    config.pop("output_dir", None)
    config["tokenizer_conf"]["token_list"] = str(DATA / "zh_token_list/char/tokens.txt")
    config["frontend_conf"]["cmvn_file"] = str(DATA / "train/am.mvn")
    auto = AutoModel(**config)
    model = auto.model
    tokenizer = auto.kwargs["tokenizer"]
    original_decoder = model.cal_decoder_with_predictor
    original_inference = model.inference
    excluded = {model.blank_id, model.sos, model.eos}
    captured = None

    def capture_decoder(*values, **kwargs):
        nonlocal captured
        scores, lengths = original_decoder(*values, **kwargs)
        top = scores.topk(5, dim=-1)
        captured = top.indices.tolist(), top.values.tolist(), lengths.tolist()
        return scores, lengths

    model.cal_decoder_with_predictor = capture_decoder
    for split in args.splits:
        output = args.output / f"{split}.candidates.{args.shard}.jsonl"
        partial = output.with_suffix(".partial")
        with partial.open("w", encoding="utf-8") as stream:
            def capture_inference(*values, **kwargs):
                nonlocal captured
                captured = None
                result = original_inference(*values, **kwargs)
                if captured is None:
                    return result
                ids, scores, lengths = captured
                for i, item in enumerate(result[0]):
                    positions = []
                    for token_ids, token_scores in zip(ids[i][: lengths[i]], scores[i]):
                        tokens = tokenizer.ids2tokens(token_ids)
                        if token_ids[0] not in excluded:
                            positions.append(list(zip(tokens, token_scores)))
                    print(json.dumps([item["key"], item["text"], positions], ensure_ascii=False),
                          file=stream)
                return result

            model.inference = capture_inference
            scp = args.output / f"{split}.{args.shard}.scp"
            start = time.perf_counter()
            results = auto.generate(input=str(scp))
            print(split, args.shard, len(results), round(time.perf_counter() - start, 2),
                  flush=True)
        partial.replace(output)


class CharLM:
    def __init__(self, sentences):
        self.counts = Counter()
        self.contexts = Counter()
        for text in sentences:
            history = "^^"
            for char in text + "$":
                for context in (history, history[-1:], ""):
                    self.counts[context + char] += 1
                    self.contexts[context] += 1
                history = history[-1] + char
        self.vocab_size = sum(len(token) == 1 for token in self.counts) + 1

    @lru_cache(maxsize=250000)
    def score(self, history, char):
        probability = (self.counts[char] + 0.1) / (
            self.contexts[""] + 0.1 * self.vocab_size
        )
        for context in (history[-1:], history):
            probability = (self.counts[context + char] + 5 * probability) / (
                self.contexts[context] + 5
            )
        return math.log(probability)


def is_han(char):
    return len(char) == 1 and "\u3400" <= char <= "\u9fff"


def rescore(positions, lm, weight, margin):
    beams = [(0.0, "")]
    for options in positions:
        if margin is not None and options[0][1] - options[1][1] > margin:
            options = options[:1]
        generated = []
        for score, text in beams:
            history = ("^^" + text)[-2:]
            for char, acoustic in options:
                if is_han(char):
                    generated.append((score + acoustic + weight * lm.score(history, char),
                                      text + char))
        beams = sorted(generated, reverse=True)[:6]
    return max(beams, key=lambda row: row[0] + weight * lm.score(("^^" + row[1])[-2:], "$"))[1]


def edit_distance(ref, hyp):
    if ref == hyp:
        return 0
    row = list(range(len(hyp) + 1))
    for i, target in enumerate(ref, 1):
        next_row = [i]
        for j, predicted in enumerate(hyp, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (target != predicted)))
        row = next_row
    return row[-1]


def oracle_distance(ref, positions):
    row = list(range(len(positions) + 1))
    for i, char in enumerate(ref, 1):
        next_row = [i]
        for j, options in enumerate(positions, 1):
            found = is_han(char) and any(token == char for token, _ in options)
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (not found)))
        row = next_row
    return row[-1]


def evaluate(args):
    train = list(read_text(DATA / "train/text", normalize=True).values())
    train_set = set(train)
    lm = CharLM(train)
    results = {"lm_training_utterances": len(train),
               "baseline_source": args.baseline_source, "splits": {}}
    chosen = None
    for split in ("dev", "test"):
        directory = args.output / split
        directory.mkdir(exist_ok=True)
        old = args.baseline / "inference-model.pt.avg10" / split / "1best_recog"
        ref = read_text(old / "text.ref", normalize=True)
        baseline = read_text(old / "text.proc", normalize=True)
        if ref != read_text(DATA / split / "text", normalize=True):
            raise ValueError(f"Current {split} transcripts differ from the baseline references")
        candidates = {}
        for path in sorted(args.output.glob(f"{split}.candidates.*.jsonl")):
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    key, greedy, positions = json.loads(line)
                    if key in candidates:
                        raise ValueError(f"Duplicate candidate {key}")
                    candidates[key] = greedy, positions
        if ref.keys() != baseline.keys() or ref.keys() != candidates.keys():
            raise ValueError(f"Coverage mismatch in {split}: "
                             f"ref {len(ref)}, baseline {len(baseline)}, candidates {len(candidates)}")
        exported_baseline = {
            key: normalize_text(greedy) for key, (greedy, _) in candidates.items()
        }
        saved_baseline_mismatches = sum(
            text != baseline[key] for key, text in exported_baseline.items()
        )
        if args.baseline_source == "exported":
            baseline = exported_baseline
            baseline_path = directory / "baseline.text.proc"
            with baseline_path.open("w", encoding="utf-8") as stream:
                for key in sorted(ref):
                    print(key, " ".join(baseline[key]), file=stream)
            subprocess.run(
                [sys.executable, "-X", "utf8", str(RECIPE / "utils/compute_wer.py"),
                 str(old / "text.ref"), str(baseline_path),
                 str(directory / "baseline.text.cer")], check=True,
            )
        eligible = {}
        greedy_mismatches = 0
        for key, (greedy, positions) in candidates.items():
            greedy_mismatches += normalize_text(greedy) != baseline[key]
            if positions and all(is_han(options[0][0]) for options in positions):
                if "".join(options[0][0] for options in positions) == baseline[key]:
                    eligible[key] = positions
        n_chars = sum(map(len, ref.values()))
        base_errors = {key: edit_distance(ref[key], text) for key, text in baseline.items()}
        excluded_errors = sum(value for key, value in base_errors.items() if key not in eligible)
        oracle_errors = excluded_errors + sum(
            oracle_distance(ref[key], options) for key, options in eligible.items()
        )
        report = {
            "utterances": len(ref), "reference_chars": n_chars, "eligible": len(eligible),
            "greedy_text_mismatches": greedy_mismatches,
            "saved_baseline_mismatches": saved_baseline_mismatches,
            "baseline_cer": 100 * sum(base_errors.values()) / n_chars,
            "top5_oracle_cer": 100 * oracle_errors / n_chars,
        }
        if split == "dev":
            grid = []
            for margin in MARGINS:
                for weight in WEIGHTS:
                    errors = excluded_errors + sum(
                        edit_distance(ref[key], rescore(options, lm, weight, margin))
                        for key, options in eligible.items()
                    )
                    grid.append((errors, weight, margin))
                    print("dev", weight, margin, round(100 * errors / n_chars, 4), flush=True)
            chosen = {
                "ungated": min(row for row in grid if row[2] is None)[1:],
                "gated": min(row for row in grid if row[2] is not None)[1:],
            }
            report["grid"] = grid
        for name, settings in chosen.items():
            start = time.perf_counter()
            decisions = {key: rescore(options, lm, *settings) for key, options in eligible.items()}
            seconds = time.perf_counter() - start
            path = directory / f"{name}.text.proc"
            with path.open("w", encoding="utf-8") as stream:
                for key in sorted(ref):
                    text = decisions.get(key, baseline[key])
                    print(key, " ".join(text), file=stream)
            score_path = directory / f"{name}.text.cer"
            subprocess.run(
                [sys.executable, "-X", "utf8", str(RECIPE / "utils/compute_wer.py"),
                 str(old / "text.ref"), str(path), str(score_path)], check=True,
            )
            group_counts = {}
            for group in ("seen", "unseen"):
                keys = [key for key, text in ref.items() if (text in train_set) == (group == "seen")]
                group_counts[group] = {
                    "utterances": len(keys),
                    "reference_chars": sum(len(ref[key]) for key in keys),
                    "baseline_errors": sum(base_errors[key] for key in keys),
                    "rescored_errors": sum(edit_distance(ref[key], decisions.get(key, baseline[key]))
                                            for key in keys),
                }
            report[name] = {
                "settings": settings, "postprocessing_seconds": seconds,
                "changed_utterances": sum(value != baseline[key] for key, value in decisions.items()),
                "official_score": score_path.read_text(encoding="utf-8").splitlines()[-3:],
                "groups": group_counts,
            }
        results["splits"][split] = report
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "evaluate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument(
        "--baseline-source", choices=("saved", "exported"), default="saved",
        help="Compare to saved 1-best or greedy predictions from the candidate export.",
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--splits", nargs="+", choices=("dev", "test"), default=["dev", "test"])
    args = parser.parse_args()
    if args.mode == "export":
        export_candidates(args)
    else:
        evaluate(args)

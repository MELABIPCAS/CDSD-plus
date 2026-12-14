"""Select character rescoring settings on dev, then score one selected setting on test."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys

from rescore_cdsd_char import DATA, RECIPE, CharLM, edit_distance, is_han, normalize_text, read_text

EXPORT = Path(sys.argv[1]).resolve()
OUTPUT = Path(__file__).resolve().parent
BASELINE = EXPORT.parent
REFERENCE_RUN = BASELINE / "char_rescoring_baseline_14.26"
ORIGINAL = (0.5, 6, 5, None)


def read_split(split):
    saved = BASELINE / "inference-model.pt.avg10" / split / "1best_recog"
    refs = read_text(saved / "text.ref", normalize=True)
    assert refs == read_text(DATA / split / "text", normalize=True)
    rows = {}
    for piece in sorted(EXPORT.glob(f"{split}.candidates.*.jsonl")):
        with piece.open(encoding="utf-8") as stream:
            for line in stream:
                key, greedy, positions = json.loads(line)
                assert key not in rows
                greedy = normalize_text(greedy)
                options = tuple(tuple((c, p) for c, p in position if is_han(c))
                                for position in positions)
                eligible = (
                    positions
                    and all(is_han(position[0][0]) for position in positions)
                    and "".join(position[0][0] for position in positions) == greedy
                )
                gaps = tuple(position[0][1] - position[1][1] for position in positions)
                rows[key] = (refs[key], greedy, options if eligible else (), gaps)
    assert rows.keys() == refs.keys()
    return rows


@lru_cache(maxsize=350000)
def lm_score(history, char, smoothing):
    if smoothing == 5:
        return lm.score(history, char)
    probability = (lm.counts[char] + 0.1) / (lm.contexts[""] + 0.1 * lm.vocab_size)
    for context in (history[-1:], history):
        probability = (lm.counts[context + char] + smoothing * probability) / (
            lm.contexts[context] + smoothing
        )
    return math.log(probability)


def decode(options, gaps, settings):
    weight, width, smoothing, temperature = settings
    beams = [(0.0, "")]
    for choices, gap in zip(options, gaps):
        position_weight = weight
        if temperature is not None:
            position_weight *= 0.5 + 0.5 * math.exp(-gap / temperature)
        paths = []
        for score, text in beams:
            history = ("^^" + text)[-2:]
            for char, acoustic in choices:
                paths.append((score + acoustic + position_weight * lm_score(history, char, smoothing), text + char))
        beams = sorted(paths, reverse=True)[:width]
    return max(beams, key=lambda item: item[0] + weight * lm_score(("^^" + item[1])[-2:], "$", smoothing))[1]


def dev_score(settings):
    errors = sum(edit_distance(ref, decode(options,gaps,settings) if options else greedy)
                 for ref,greedy,options,gaps in dev_rows.values())
    return settings, errors


def settings_record(settings, errors, chars):
    weight,width,smoothing,temp = settings
    return dict(weight=weight,beam_width=width,backoff_strength=smoothing,
                confidence_temperature=temp,errors=errors,reference_chars=chars,
                cer=errors/chars*100)


def run():
    global lm, dev_rows
    train = read_text(DATA / "train/text", normalize=True)
    lm = CharLM(train.values())
    dev_rows = read_split("dev")
    dev_chars = sum(len(row[0]) for row in dev_rows.values())
    configs = [
        *[(weight,width,5,None) for weight,width in product((0.35,0.425,0.5,0.575,0.65),(6,12))],
        *[(weight,6,smoothing,None) for weight,smoothing in product((0.425,0.5,0.575),(2,10))],
        *[(weight,6,5,temp) for weight,temp in product((0.5,0.65,0.8),(1.0,2.0))],
    ]
    assert len(set(configs)) == len(configs)
    results = []
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("fork")) as pool:
        for settings, errors in pool.map(dev_score, configs):
            record = settings_record(settings, errors, dev_chars)
            results.append((settings, errors))
            print("dev", record, flush=True)

    original_errors = dict(results)[ORIGINAL]
    assert original_errors == 10217, original_errors
    settings, errors = min(
        results, key=lambda item: (item[1], item[0] != ORIGINAL, item[0][1], item[0][3] is not None)
    )
    summary = dict(lm_training_utterances=len(train), dev_utterances=len(dev_rows),
                   dev_grid=[settings_record(s, e, dev_chars) for s,e in results],
                   selected=settings_record(settings, errors, dev_chars))
    summary_path = OUTPUT / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if errors >= original_errors:
        print("No improvement on dev. Kept the archived result.", flush=True)
        return
    print("Selected on dev:", summary["selected"], flush=True)

    test_rows = read_split("test")
    hyp_path = OUTPUT / "selected.test.text.proc"
    score_path = OUTPUT / "selected.test.text.cer"
    test_chars = sum(len(row[0]) for row in test_rows.values())
    test_errors = 0
    sen_errors = 0
    overlap = set(train.values())
    groups = {name: Counter() for name in ("seen","unseen")}
    with hyp_path.open("w", encoding="utf-8") as stream:
        for key,(ref,greedy,options,gaps) in sorted(test_rows.items()):
            hyp = decode(options,gaps,settings) if options else greedy
            print(key, " ".join(hyp), file=stream)
            errors = edit_distance(ref,hyp)
            test_errors += errors
            sen_errors += ref != hyp
            group = groups["seen" if ref in overlap else "unseen"]
            group.update(utterances=1,reference_chars=len(ref),errors=errors)
    ref_path = BASELINE / "inference-model.pt.avg10/test/1best_recog/text.ref"
    subprocess.run([sys.executable, str(RECIPE/"utils/compute_wer.py"), str(ref_path),
                    str(hyp_path), str(score_path)], check=True)
    lines = score_path.read_text().splitlines()[-3:]
    assert f"[ {test_errors} / {test_chars}," in lines[0]
    assert f"[ {sen_errors} / {len(test_rows)} ]" in lines[1]
    assert "0 not present" in lines[-1]
    previous = json.loads((REFERENCE_RUN/"summary.json").read_text())
    summary["test"] = dict(
        utterances=len(test_rows), reference_chars=test_chars,
        errors=test_errors, cer=test_errors/test_chars*100, ser=sen_errors/len(test_rows)*100,
        groups=groups, official_score=lines,
        archived_score=previous["splits"]["test"]["ungated"]["official_score"]
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    run()

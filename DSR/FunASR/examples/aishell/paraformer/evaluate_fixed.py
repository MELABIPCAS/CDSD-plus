"""Score greedy and the previously selected LM configurations on both splits."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys

from rescore_cdsd_char import DATA, RECIPE, CharLM, edit_distance, read_text, rescore

output = Path(sys.argv[1]).resolve()
baseline = output.parent
source = baseline / "char_rescoring_dev_search.HQaq5I"
spec = spec_from_file_location("previous_search", source / "search.py")
search = module_from_spec(spec)
spec.loader.exec_module(search)
selected = json.loads((source / "summary.json").read_text())["selected"]
fixed = tuple(selected[key] for key in
              ("weight", "beam_width", "backoff_strength", "confidence_temperature"))
assert fixed == (0.425, 6, 2, None)
train = read_text(DATA / "train/text", normalize=True)
train_texts = set(train.values())
search.lm = CharLM(train.values())

report = {
    "lm_training_utterances": len(train), "full_position_settings": selected,
    "low_confidence_settings": {"weight": 0.25, "beam_width": 6,
                                "backoff_strength": 5, "margin": 2.0},
    "splits": {},
}
for split in ("dev", "test"):
    out = output / split
    out.mkdir(exist_ok=True)
    archive = baseline / "inference-model.pt.avg10" / split / "1best_recog"
    saved = read_text(archive / "text.proc", normalize=True)
    rows = search.read_split(split)
    assert rows.keys() == saved.keys()
    all_options = {}
    for path in sorted(output.glob(f"{split}.candidates.*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                key, _, positions = json.loads(line)
                assert key not in all_options
                all_options[key] = positions
    assert all_options.keys() == rows.keys()
    result = {
        "utterances": len(rows),
        "saved_greedy_mismatches": sum(greedy != saved[key]
                                       for key, (_, greedy, _, _) in rows.items())}
    for mode in ("greedy", "low_confidence", "full_position"):
        hypothesis = out / f"{mode}.text.proc"
        metrics = {group: Counter() for group in ("seen", "unseen")}
        with hypothesis.open("w", encoding="utf-8") as stream:
            for key, (ref, greedy, options, gaps) in sorted(rows.items()):
                hyp = greedy
                if options and mode == "low_confidence":
                    hyp = rescore(all_options[key], search.lm, 0.25, 2.0)
                if options and mode == "full_position":
                    hyp = search.decode(options, gaps, fixed)
                print(key, " ".join(hyp), file=stream)
                group = metrics["seen" if ref in train_texts else "unseen"]
                group.update(utterances=1, chars=len(ref), errors=edit_distance(ref, hyp),
                             sentence_errors=int(ref != hyp))
        path = out / f"{mode}.text.cer"
        subprocess.run([sys.executable, str(RECIPE / "utils/compute_wer.py"),
                        str(archive / "text.ref"), str(hypothesis), str(path)], check=True)
        lines = path.read_text(encoding="utf-8").splitlines()[-3:]
        n = sum(v["chars"] for v in metrics.values())
        e = sum(v["errors"] for v in metrics.values())
        se = sum(v["sentence_errors"] for v in metrics.values())
        assert f"[ {e} / {n}," in lines[0]
        assert f"[ {se} / {len(rows)} ]" in lines[1]
        assert "0 not present" in lines[2]
        for group in metrics.values():
            group["cer_percent"] = 100 * group["errors"] / group["chars"]
        result[mode] = {"cer_percent": 100*e/n, "ser_percent": 100*se/len(rows),
                        "groups": metrics, "official_score": lines}
        print(split, mode, *lines, sep=" | ", flush=True)
    report["splits"][split] = result
    print(split, "saved greedy mismatches:", result["saved_greedy_mismatches"], flush=True)
(output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

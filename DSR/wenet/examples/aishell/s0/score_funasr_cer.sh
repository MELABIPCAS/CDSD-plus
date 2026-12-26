#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    printf 'Usage: %s REF_TEXT HYP_TEXT [OUTPUT_DIR]\n' "$0" >&2
    exit 2
fi

reference=$1
prediction=$2
out_dir=${3:-"$(dirname -- "$prediction")/cer_funasr"}
recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
funasr_utils="$recipe_dir/../../../../FunASR/examples/aishell/paraformer/utils"
python_bin=${PYTHON_BIN:-python3}

mkdir -p -- "$out_dir"
tmp_dir=$(mktemp -d -- "$out_dir/.score.XXXXXX")
trap 'rm -rf -- "$tmp_dir"' EXIT

"$python_bin" "$funasr_utils/postprocess_text_zh.py" "$reference" "$tmp_dir/text.ref"
"$python_bin" "$funasr_utils/postprocess_text_zh.py" "$prediction" "$tmp_dir/text.proc"

"$python_bin" - "$tmp_dir" "$out_dir" "$reference" "$prediction" <<'PY'
from pathlib import Path
import sys

staging, output, reference, prediction = map(Path, sys.argv[1:])
inputs = {reference.resolve(), prediction.resolve()}
for name in ("text.ref", "text.proc", "text.cer"):
    if (output / name).resolve() in inputs:
        raise SystemExit(f"Output would overwrite an input: {output / name}")

def read_ids(file):
    keys = set()
    with file.open(encoding="utf-8") as stream:
        for line in stream:
            key = line.split(maxsplit=1)[0]
            if key in keys:
                raise SystemExit(f"Duplicate utterance ID in {file.name}: {key}")
            keys.add(key)
    if not keys:
        raise SystemExit(f"No utterances in {file.name}")
    return keys

ref_ids = read_ids(staging / "text.ref")
hyp_ids = read_ids(staging / "text.proc")
if ref_ids != hyp_ids:
    missing = ref_ids - hyp_ids
    extra = hyp_ids - ref_ids
    raise SystemExit(
        f"ID mismatch: {len(missing)} missing, {len(extra)} extra. "
        f"Examples: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}"
    )
print(f"Matched utterances: {len(ref_ids):,}")
PY

"$python_bin" "$funasr_utils/compute_wer.py" \
    "$tmp_dir/text.ref" "$tmp_dir/text.proc" "$tmp_dir/text.cer"

mv -- "$tmp_dir/text.ref" "$tmp_dir/text.proc" "$tmp_dir/text.cer" "$out_dir/"
tail -n 3 -- "$out_dir/text.cer"

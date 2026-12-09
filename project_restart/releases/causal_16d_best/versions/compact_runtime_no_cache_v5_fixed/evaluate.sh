#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$root/../../../../.." && pwd)"
data="${1:?raw parquet path required}"
python_bin="${PYTHON_BIN:-python}"
device="${EVAL_DEVICE:-cuda:0}"

evaluator="$repo/project/project/script/evaluate.py"
if [[ ! -f "$evaluator" ]]; then
  evaluator="$repo/project/script/evaluate.py"
fi
if [[ ! -f "$evaluator" ]]; then
  echo "official evaluate.py not found under $repo" >&2
  exit 1
fi

exec "$python_bin" "$evaluator" \
  --data "$data" \
  --commit_dir "$root/commit" \
  --date 16 17 18 19 \
  --device "$device"

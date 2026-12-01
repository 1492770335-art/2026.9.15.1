#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="${1:?usage: ./train.sh /path/to/public.parquet [output_dir]}"
output="${2:-$root/training_output}"
source="${TRAINING_SOURCE:-$root/training/source}"
python_bin="${PYTHON_BIN:-python}"

export PYTHONPATH="$root:$source:${PYTHONPATH:-}"
exec "$python_bin" -m training.train \
  --run-dir "$root" \
  --source "$source" \
  --parquet "$data" \
  --output "$output" \
  --base-commit "$root/../compact_runtime_no_cache_v1/commit" \
  --device "${TRAINING_DEVICE:-cuda:0}"

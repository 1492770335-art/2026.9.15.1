#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="${1:?usage: ./train.sh /path/to/public.parquet [output_dir]}"
output="${2:-$root/training_output}"
source="${TRAINING_SOURCE:-$root/training/source}"
python_bin="${PYTHON_BIN:-python}"
base_commit="$root/commit"
if [[ ! -f "$base_commit/model/Model_0.pth" ]]; then
  base_commit="$root/../compact_runtime_no_cache_v4/commit"
fi
for target in Model_0.pth Model_1.pth Model_2.pth; do
  if [[ ! -f "$base_commit/model/$target" ]]; then
    echo "missing base weight: $base_commit/model/$target" >&2
    exit 1
  fi
done

export PYTHONPATH="$root:$source:${PYTHONPATH:-}"
"$python_bin" -m training.train \
  --run-dir "$root" \
  --source "$source" \
  --parquet "$data" \
  --output "$output" \
  --base-commit "$base_commit" \
  --device "${TRAINING_DEVICE:-cuda:0}"

mkdir -p "$root/commit/model"
for target in Model_0.pth Model_1.pth Model_2.pth; do
  cp "$base_commit/model/$target" "$root/commit/model/$target"
done
cp "$output/model/partial_curve.npz" "$root/commit/model/partial_curve.npz"
echo "local model materialized at $root/commit/model" >&2

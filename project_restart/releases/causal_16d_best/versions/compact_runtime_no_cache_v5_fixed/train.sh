#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="${1:?usage: ./train.sh /path/to/public.parquet [output_dir]}"
output="${2:-$root/training_output}"
python_bin="${PYTHON_BIN:-python}"
device="${TRAINING_DEVICE:-cuda:0}"

export PYTHONPATH="$root:${PYTHONPATH:-}"
"$python_bin" -m training.train \
  --parquet "$data" \
  --output "$output" \
  --device "$device"

mkdir -p "$root/commit/model" "$root/commit/conf"
rm -f "$root/commit/model/partial_curve.npz"
for target in Model_0 Model_1 Model_2; do
  cp "$output/model/${target}.pth" "$root/commit/model/${target}.pth"
  cp "$output/conf/${target}.json" "$root/commit/conf/${target}.json"
done
cp "$output/training_timing.json" "$root/training_timing.json"
cp "$output/partial_curve.json" "$root/partial_curve.json"
echo "end-to-end trained weights materialized at $root/commit/model" >&2

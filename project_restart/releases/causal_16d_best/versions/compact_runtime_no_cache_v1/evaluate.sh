#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$root/../../../../.." && pwd)"
data="${1:?raw parquet path required}"
exec python "$repo/project/script/evaluate.py" \
  --data "$data" \
  --commit_dir "$root/commit" \
  --date 16 17 18 19 \
  --device cuda:0


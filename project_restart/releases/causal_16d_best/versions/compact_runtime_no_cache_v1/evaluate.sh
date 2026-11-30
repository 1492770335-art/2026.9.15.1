#!/usr/bin/env bash
set -euo pipefail
data="${1:?raw parquet path required}"
exec python project/project/script/evaluate.py --data "$data" --commit_dir "$(dirname "$0")/commit" --date 16 17 18 19 --device cuda:0


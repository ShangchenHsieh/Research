#!/usr/bin/env bash
# Run the non-DDQN replay for nUEs = 1..MAX on the Zenodo traces, JOBS runs in parallel (largest first).
# Usage: scripts/sweep.sh <repo-root> <dataset-dir> <out-dir> [JOBS=6] [MAX_UES=20]
set -euo pipefail
export REPO=$(cd "$1" && pwd) DATA=$(cd "$2" && pwd)
JOBS=${4:-6}; MAX=${5:-20}
export HERE=$(cd "$(dirname "$0")/.." && pwd)
export PY="$HERE/.venv/bin/python"
mkdir -p "$3/logs"; export OUT=$(cd "$3" && pwd)
seq "$MAX" -1 1 | xargs -n 1 -P "$JOBS" "$HERE/scripts/run_one.sh"

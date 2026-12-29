#!/usr/bin/env bash
#SBATCH --job-name=hosim-fail-analyze
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Runs after both arrays (afterany). Exits 1 if a run is missing or a check fails, so the mail subject says FAILED.
set -euo pipefail
source "$EXP_DIR/config.sh"; source "$EXP_DIR/scripts/lib.sh"
use_env 1
python "$EXP_DIR/scripts/analyze.py" --outputs "$OUT" --src "$SRC" --scenarios "${SCENARIOS[@]}" \
  --n-list "${N_LIST[@]}" --seeds "${SEEDS[@]}" --policies "${POLICIES[@]}" --failed-cells "${FAULT_CELLS[@]%%:*}" \
  --interval "$INTERVAL" --sources "$SOURCE_S0" "$SOURCE_S1" --cost "$COST" \
  --sweep-csv "$REPO_ROOT/experiments/2026-11-30-hpc-minstay-sweep/outputs/summary/sweep.csv"

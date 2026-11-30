#!/usr/bin/env bash
#SBATCH --job-name=hosim-minstay-compare
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Runs after the min-stay array (afterany). Writes outputs/summary/ and exits 1 if a task is missing or failed,
# so the Slurm mail subject says FAILED.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
use_env
mkdir -p "$OUT/summary"
python "$EXP_DIR/scripts/compare_minstay.py" --outputs "$OUT" --source "$SOURCE_OUT" --min-stay "$MIN_STAY" \
  --costs "${COSTS[@]}" --n-list "${N_LIST[@]}" --seeds "${TRAIN_SEEDS[@]}"

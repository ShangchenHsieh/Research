#!/usr/bin/env bash
#SBATCH --job-name=hosim-hold-compare
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Runs after the sweep array (afterany). Writes outputs/summary/ and exits 1 if a task is missing or failed,
# or if a stay is shorter than its hold, so the Slurm mail subject says FAILED.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
use_env
mkdir -p "$OUT/summary"
PREV=(); [[ -f "$PREV_COMPARE" ]] && PREV=(--prev-compare "$PREV_COMPARE")
python "$EXP_DIR/scripts/compare_sweep.py" --outputs "$OUT" --source "$SOURCE_OUT" --src "$SRC" \
  --min-stays "${MIN_STAYS[@]}" --costs "${COSTS[@]}" --n-list "${N_LIST[@]}" --seeds "${TRAIN_SEEDS[@]}" \
  --interval "$INTERVAL" --return-window "$RETURN_WINDOW" ${PREV[@]+"${PREV[@]}"}

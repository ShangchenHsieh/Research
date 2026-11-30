#!/usr/bin/env bash
#SBATCH --job-name=hosim-minstay
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One array task = the trained agents of (cost, N, seed) from the source run, loaded and tested on the
# full trace as a frozen greedy policy (epsilon = 0, no updates) with --min-stay MIN_STAY.
# Same command as the source run's ddqn_test_array.sbatch, plus --min-stay.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
task_def "$SLURM_ARRAY_TASK_ID"
if is_ok minstay "$NAME"; then echo "[minstay] $NAME already done"; exit 0; fi
status_begin minstay "$NAME"
use_env
[[ -f "$MODEL/agent_model_0.weights.h5" ]] || die "trained agents missing: $MODEL"
D="$RUN_DIR/test-frozen-minstay$MIN_STAY"
rm -rf "$D"; mkdir -p "$D"
echo "[minstay] $NAME: $MODEL -> $D"
# shellcheck disable=SC2046
python "$SRC/train_ddqn.py" --trace "$TRACE" --out "$D" --n-ues "$N" --seed "$SEED" --load "$MODEL" \
  --frozen-eval --min-stay "$MIN_STAY" $(cost_flags_ddqn "$COST") > "$D/stdout.log" 2>&1
[[ -f "$D/results/DDQN/scenario-score.txt" ]] || die "no scenario-score.txt in $D"
gzip -f "$D/train_ddqn.log"

#!/usr/bin/env bash
#SBATCH --job-name=hosim-hold
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One array task = the trained agents of (cost, N, seed) from the source run, loaded and tested on the
# full trace as a frozen greedy policy (epsilon = 0, no updates) with --min-stay K (one hold of the sweep).
# Same command as the source run's ddqn_test_array.sbatch, plus --min-stay.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
task_def "$SLURM_ARRAY_TASK_ID"
if is_ok sweep "$NAME"; then echo "[sweep] $NAME already done"; exit 0; fi
status_begin sweep "$NAME"
use_env
[[ -f "$MODEL/agent_model_0.weights.h5" ]] || die "trained agents missing: $MODEL"
rm -rf "$TEST_DIR"; mkdir -p "$TEST_DIR"
echo "[sweep] $NAME: $MODEL -> $TEST_DIR"
# shellcheck disable=SC2046
python "$SRC/train_ddqn.py" --trace "$TRACE" --out "$TEST_DIR" --n-ues "$N" --seed "$SEED" --load "$MODEL" \
  --frozen-eval --min-stay "$K" $(cost_flags_ddqn "$COST") > "$TEST_DIR/stdout.log" 2>&1
[[ -f "$TEST_DIR/results/DDQN/scenario-score.txt" ]] || die "no scenario-score.txt in $TEST_DIR"
gzip -f "$TEST_DIR/train_ddqn.log"

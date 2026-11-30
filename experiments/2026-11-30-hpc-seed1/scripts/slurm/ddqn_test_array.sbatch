#!/usr/bin/env bash
#SBATCH --job-name=hosim-ddqntest
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Stage 3. One array task = the trained agents of (cost, N, seed), loaded from train_results/ and tested
# on the full trace as a frozen greedy policy (epsilon = 0, no updates). This is the network alone,
# without the paper's online learning during the test. Runs after the train array ends.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
task_ddqntest "$SLURM_ARRAY_TASK_ID"
if is_ok ddqntest "$NAME"; then echo "[ddqntest] $NAME already done"; exit 0; fi
status_begin ddqntest "$NAME"
use_env
MODEL="$RUN_DIR/train/results/DDQN/train_results"
[[ -d "$MODEL" ]] || die "trained agents missing: $MODEL (did the train task fail?)"
D="$RUN_DIR/test-frozen"
rm -rf "$D"; mkdir -p "$D"
echo "[ddqntest] $NAME: $MODEL -> $D"
# shellcheck disable=SC2046
python "$SRC/train_ddqn.py" --trace "$TRACE" --out "$D" --n-ues "$N" --seed "$SEED" --load "$MODEL" \
  --frozen-eval $(cost_flags_ddqn "$COST") > "$D/stdout.log" 2>&1
[[ -f "$D/results/DDQN/scenario-score.txt" ]] || die "no scenario-score.txt in $D"
gzip -f "$D/train_ddqn.log"

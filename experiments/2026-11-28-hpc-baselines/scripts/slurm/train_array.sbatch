#!/usr/bin/env bash
#SBATCH --job-name=hosim-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Stage 2. One array task = one DDQN run for (cost, N, seed), paper protocol [paper, Sec. V-A]:
# train 900 episodes on the 100-fold thinned trace, then test online on the full trace (agents keep
# learning). Output: <run>/train/results/DDQN/ (the paper's DDQN numbers) and
# <run>/train/results/DDQN/train_results/ (weights after training, before the online test).
# Resumable: a task with status ok is skipped.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
task_train "$SLURM_ARRAY_TASK_ID"
if is_ok train "$NAME"; then echo "[train] $NAME already done"; exit 0; fi
status_begin train "$NAME"
use_env
is_ok tests python || die "unit tests did not pass (outputs/status/tests/python.json)"
D="$RUN_DIR/train"
rm -rf "$D"; mkdir -p "$D"
echo "[train] $NAME -> $D"
# shellcheck disable=SC2046
python "$SRC/train_ddqn.py" --trace "$TRACE" --out "$D" --n-ues "$N" --episodes "$EPISODES" \
  --train-stride "$TRAIN_STRIDE" --seed "$SEED" $(cost_flags_ddqn "$COST") > "$D/stdout.log" 2>&1
[[ -d "$D/results/DDQN/train_results" && -f "$D/results/DDQN/scenario-score.txt" ]] || die "outputs missing in $D"
gzip -f "$D/train_ddqn.log"

#!/usr/bin/env bash
#SBATCH --job-name=hosim-baseline
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Stage 4. One array task = A3 (Rel-15), CHO (Rel-16), SBGH and ideal-SBGH on the trace for (cost, N),
# with the unmodified main.py --trace (experiments/2026-11-28/scripts/run_replay_opts.py).
# Independent of the DDQN, so it runs in parallel with training.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
task_baseline "$SLURM_ARRAY_TASK_ID"
if is_ok baseline "$NAME"; then echo "[baseline] $NAME already done"; exit 0; fi
status_begin baseline "$NAME"
use_env
is_ok tests python || die "unit tests did not pass (outputs/status/tests/python.json)"
RUN="$RUN_ROOT/nUE-$(printf %02d "$N")"
rm -rf "$RUN"; mkdir -p "$RUN_ROOT"
echo "[baseline] $NAME -> $RUN"
# shellcheck disable=SC2046
python "$EXP_DIR/scripts/hpc_replay.py" --src "$SRC" --dataset "$TRACE" --out "$RUN_ROOT" --n-ues "$N" \
  -- $(cost_flags_main "$COST") > "$RUN.log" 2>&1
[[ -f "$RUN/results/handover-metrics.csv" ]] || die "no handover-metrics.csv in $RUN"

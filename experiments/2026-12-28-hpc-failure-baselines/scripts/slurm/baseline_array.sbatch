#!/usr/bin/env bash
#SBATCH --job-name=hosim-fail-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One array task = A3, CHO, SBGH and ideal-SBGH on one (scenario, N), with the unmodified main.py --trace.
set -euo pipefail
source "$EXP_DIR/config.sh"; source "$EXP_DIR/scripts/lib.sh"
task_baseline "$SLURM_ARRAY_TASK_ID"
if is_ok baseline "$NAME"; then echo "[baseline] $NAME already done"; exit 0; fi
T0=$(date +%s); trap 'status_write baseline "$NAME" $? $T0' EXIT
use_env "${SLURM_CPUS_PER_TASK:-1}"
rm -rf "$RUN_DIR"; mkdir -p "$RUN_ROOT"
cost=(); [[ "$COST" == interruption ]] && cost=(--hoCost interruption --hoInterruption "$HO_INTERRUPTION")
echo "[baseline] $NAME -> $RUN_DIR"
python "$REPO_ROOT/experiments/2026-11-28-hpc-baselines/scripts/hpc_replay.py" --src "$SRC" \
  --dataset "$(scenario_trace "$SCEN")" --out "$RUN_ROOT" --n-ues "$N" -- ${cost[@]+"${cost[@]}"} > "$RUN_DIR.log" 2>&1
[[ -f "$RUN_DIR/results/handover-metrics.csv" ]] || die "no handover-metrics.csv in $RUN_DIR"
del=(); [[ "$KEEP_CSV" == 0 ]] && del=(--delete-csv)
python "$EXP_DIR/scripts/pack_run.py" "$RUN_DIR/results" ${del[@]+"${del[@]}"}

# Shared functions. Source after config.sh.

die() { echo "ERROR: $*" >&2; exit 1; }

use_env() {  # use_env <threads>
  [[ -x "$ENV_PREFIX/bin/python" ]] || die "environment missing: $ENV_PREFIX (run 2026-11-28-hpc-baselines/scripts/00_setup_login.sh)"
  export PATH="$ENV_PREFIX/bin:$PATH"
  export OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" OPENBLAS_NUM_THREADS="$1"
  export TF_NUM_INTRAOP_THREADS="$1" TF_NUM_INTEROP_THREADS=1
  export TF_CPP_MIN_LOG_LEVEL=3 MPLBACKEND=Agg PYTHONHASHSEED=0 MPLCONFIGDIR="$SW_DIR/mplconfig"
  mkdir -p "$MPLCONFIGDIR"
}

scenario_trace() { [[ "$1" == normal ]] && echo "$TRACE" || echo "$FAULT_ROOT/$1"; }
source_of_seed() { local v="SOURCE_S$1"; [[ -n "${!v:-}" ]] || die "no SOURCE_S$1 in config.sh"; echo "${!v}"; }

# DDQN: one task per (scenario, N, seed); the task runs all POLICIES.
count_ddqn() { echo $(( ${#SCENARIOS[@]} * ${#N_LIST[@]} * ${#SEEDS[@]} )); }
task_ddqn() {  # sets SCEN N SEED NAME RUN_DIR MODEL
  local i=$1 ns=${#SEEDS[@]} nn=${#N_LIST[@]}
  SCEN="${SCENARIOS[$(( i / (nn * ns) ))]}"; N="${N_LIST[$(( (i / ns) % nn ))]}"; SEED="${SEEDS[$(( i % ns ))]}"
  local nue; nue="nUE-$(printf %02d "$N")"
  NAME="$SCEN-$nue-s$SEED"
  RUN_DIR="$OUT/runs/$SCEN/ddqn/$nue/seed-$SEED"
  MODEL="$(source_of_seed "$SEED")/runs/ddqn/$COST/$nue/seed-$SEED/train/results/DDQN/train_results"
}
# Baselines: one task per (scenario, N); the task runs A3, CHO, SBGH, ideal-SBGH.
count_baseline() { echo $(( ${#SCENARIOS[@]} * ${#N_LIST[@]} )); }
task_baseline() {  # sets SCEN N NAME RUN_ROOT RUN_DIR
  local i=$1 nn=${#N_LIST[@]}
  SCEN="${SCENARIOS[$(( i / nn ))]}"; N="${N_LIST[$(( i % nn ))]}"
  NAME="$SCEN-nUE-$(printf %02d "$N")"
  RUN_ROOT="$OUT/runs/$SCEN/baseline"; RUN_DIR="$RUN_ROOT/nUE-$(printf %02d "$N")"
}

# ---- Status markers: outputs/status/<stage>/<name>.json ----
is_ok() { grep -q '"state": "ok"' "$OUT/status/$1/$2.json" 2>/dev/null; }
status_write() {  # status_write <stage> <name> <exit code> <start time>
  local state=ok; [[ $3 -eq 0 ]] || state=fail
  mkdir -p "$OUT/status/$1"
  printf '{"name": "%s", "state": "%s", "exit": %d, "host": "%s", "job": "%s", "start": %d, "wall_s": %d}\n' \
    "$2" "$state" "$3" "$(hostname)" "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}" \
    "$4" $(( $(date +%s) - $4 )) > "$OUT/status/$1/$2.json"
}

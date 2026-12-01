# Shared functions. Source after config.sh.

die() { echo "ERROR: $*" >&2; exit 1; }

# Python environment from 2026-11-28-hpc-baselines/scripts/00_setup_login.sh; one thread per CPU.
use_env() {
  [[ -x "$ENV_PREFIX/bin/python" ]] || die "environment missing: $ENV_PREFIX (run 2026-11-28-hpc-baselines/scripts/00_setup_login.sh)"
  export PATH="$ENV_PREFIX/bin:$PATH"
  local n="${SLURM_CPUS_PER_TASK:-1}"
  export OMP_NUM_THREADS="$n" MKL_NUM_THREADS="$n" OPENBLAS_NUM_THREADS="$n"
  export TF_NUM_INTRAOP_THREADS="$n" TF_NUM_INTEROP_THREADS=1
  export TF_CPP_MIN_LOG_LEVEL=3 MPLBACKEND=Agg PYTHONHASHSEED=0 MPLCONFIGDIR="$SW_DIR/mplconfig"
  mkdir -p "$MPLCONFIGDIR"
}

# One task per (min stay, cost, N, seed); min stay is the outer loop.
count_tasks() { echo $(( ${#MIN_STAYS[@]} * ${#COSTS[@]} * ${#N_LIST[@]} * ${#TRAIN_SEEDS[@]} )); }
task_def() {  # sets K COST N SEED NAME RUN_DIR TEST_DIR SRC_RUN_DIR MODEL
  local i=$1 ns=${#TRAIN_SEEDS[@]} nn=${#N_LIST[@]} nc=${#COSTS[@]}
  K="${MIN_STAYS[$(( i / (nc * nn * ns) ))]}"
  COST="${COSTS[$(( (i / (nn * ns)) % nc ))]}"; N="${N_LIST[$(( (i / ns) % nn ))]}"; SEED="${TRAIN_SEEDS[$(( i % ns ))]}"
  local rel="$COST/nUE-$(printf %02d "$N")/seed-$SEED"
  NAME="hold$K-$COST-n$(printf %02d "$N")-s$SEED"
  RUN_DIR="$OUT/runs/ddqn/$rel"
  TEST_DIR="$RUN_DIR/test-frozen-minstay$K"
  SRC_RUN_DIR="$SOURCE_OUT/runs/ddqn/$rel"
  MODEL="$SRC_RUN_DIR/train/results/DDQN/train_results"   # agents before the online test, as in test-frozen
}

# train_ddqn.py flags for a handover cost (empty for the released latency cost).
cost_flags_ddqn() { [[ "$1" == interruption ]] && echo "--ho-cost interruption --ho-interruption $HO_INTERRUPTION"; true; }

# ---- Status markers: outputs/status/<stage>/<name>.json ----
is_ok() { grep -q '"state": "ok"' "$OUT/status/$1/$2.json" 2>/dev/null; }
status_begin() {
  STATUS_FILE="$OUT/status/$1/$2.json"; STATUS_T0=$(date +%s)
  mkdir -p "$(dirname "$STATUS_FILE")"
  trap 'status_end $?' EXIT
}
status_end() {
  local rc=$1 state=ok
  [[ $rc -eq 0 ]] || state=fail
  printf '{"name": "%s", "state": "%s", "exit": %d, "host": "%s", "job": "%s", "start": %d, "wall_s": %d}\n' \
    "$(basename "$STATUS_FILE" .json)" "$state" "$rc" "$(hostname)" \
    "${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}" "$STATUS_T0" \
    $(( $(date +%s) - STATUS_T0 )) > "$STATUS_FILE"
}

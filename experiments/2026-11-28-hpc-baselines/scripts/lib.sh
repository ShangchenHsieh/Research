# Shared functions. Source after config.sh.
# Each array stage has count_<stage> (number of tasks) and task_<stage> <index> (sets the task variables).

die() { echo "ERROR: $*" >&2; exit 1; }

# Python environment from 00_setup_login.sh; one thread per CPU of the job.
use_env() {
  [[ -x "$ENV_PREFIX/bin/python" ]] || die "environment missing: $ENV_PREFIX (run scripts/00_setup_login.sh)"
  export PATH="$ENV_PREFIX/bin:$PATH"
  local n="${SLURM_CPUS_PER_TASK:-1}"
  export OMP_NUM_THREADS="$n" MKL_NUM_THREADS="$n" OPENBLAS_NUM_THREADS="$n"
  export TF_NUM_INTRAOP_THREADS="$n" TF_NUM_INTEROP_THREADS=1
  export TF_CPP_MIN_LOG_LEVEL=3 MPLBACKEND=Agg PYTHONHASHSEED=0 MPLCONFIGDIR="$SW_DIR/mplconfig"
  mkdir -p "$MPLCONFIGDIR"
}

# ---- Task tables ----
# DDQN: one task per (cost, N, seed). The train and the frozen-test arrays use the same index.
count_ddqn() { echo $(( ${#COSTS[@]} * ${#N_LIST[@]} * ${#TRAIN_SEEDS[@]} )); }
task_ddqn() {  # sets COST N SEED NAME RUN_DIR
  local i=$1 ns=${#TRAIN_SEEDS[@]} nn=${#N_LIST[@]}
  COST="${COSTS[$(( i / (nn * ns) ))]}"; N="${N_LIST[$(( (i / ns) % nn ))]}"; SEED="${TRAIN_SEEDS[$(( i % ns ))]}"
  NAME="$COST-n$(printf %02d "$N")-s$SEED"
  RUN_DIR="$OUT/runs/ddqn/$COST/nUE-$(printf %02d "$N")/seed-$SEED"
}
count_train() { count_ddqn; }
task_train() { task_ddqn "$1"; NAME="train-$NAME"; }
count_ddqntest() { count_ddqn; }
task_ddqntest() { task_ddqn "$1"; NAME="ddqntest-$NAME"; }

# Baselines: one task per (cost, N); one task runs A3, CHO, SBGH and ideal-SBGH.
count_baseline() { echo $(( ${#COSTS[@]} * ${#N_LIST[@]} )); }
task_baseline() {  # sets COST N NAME RUN_ROOT (the run goes to RUN_ROOT/nUE-XX)
  local i=$1 nn=${#N_LIST[@]}
  COST="${COSTS[$(( i / nn ))]}"; N="${N_LIST[$(( i % nn ))]}"
  NAME="baseline-$COST-n$(printf %02d "$N")"
  RUN_ROOT="$OUT/runs/baseline/$COST"
}

# main.py / train_ddqn.py flags for a handover cost (empty for the released latency cost).
cost_flags_main() { [[ "$1" == interruption ]] && echo "--hoCost interruption --hoInterruption $HO_INTERRUPTION"; true; }
cost_flags_ddqn() { [[ "$1" == interruption ]] && echo "--ho-cost interruption --ho-interruption $HO_INTERRUPTION"; true; }

# ---- Status markers: outputs/status/<stage>/<name>.json ----
is_ok() { grep -q '"state": "ok"' "$OUT/status/$1/$2.json" 2>/dev/null; }
status_begin() {  # status_begin <stage> <name>; the EXIT trap writes the final state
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

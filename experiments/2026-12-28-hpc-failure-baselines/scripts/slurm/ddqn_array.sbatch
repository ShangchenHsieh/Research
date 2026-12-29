#!/usr/bin/env bash
#SBATCH --job-name=hosim-fail-ddqn
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One array task = the trained agents of (N, seed), tested on one scenario with every policy of POLICIES.
# The agents were trained on the trace without a fault. The policies run in parallel, one CPU each.
set -euo pipefail
source "$EXP_DIR/config.sh"; source "$EXP_DIR/scripts/lib.sh"
task_ddqn "$SLURM_ARRAY_TASK_ID"
use_env 1
[[ -f "$MODEL/agent_model_0.weights.h5" ]] || die "trained agents missing: $MODEL"
DATA="$(scenario_trace "$SCEN")"; [[ -f "$DATA/parameters.json" ]] || die "trace missing: $DATA"

run_policy() (  # run_policy <online|frozen>-hold<K>
  set -euo pipefail
  # No `local`: this function is a subshell, and the EXIT trap must still see the variables.
  pol=$1; name="$NAME-$1"; dir="$RUN_DIR/$1"; t0=$(date +%s)
  if is_ok ddqn "$name"; then echo "[ddqn] $name already done"; exit 0; fi
  trap 'status_write ddqn "$name" $? "$t0"' EXIT
  rm -rf "$dir"; mkdir -p "$dir"
  mode=(); [[ "$pol" == frozen-* ]] && mode=(--frozen-eval)
  cost=(); [[ "$COST" == interruption ]] && cost=(--ho-cost interruption --ho-interruption "$HO_INTERRUPTION")
  python "$SRC/train_ddqn.py" --trace "$DATA" --out "$dir" --n-ues "$N" --seed "$SEED" --load "$MODEL" \
    --min-stay "${pol##*hold}" ${mode[@]+"${mode[@]}"} ${cost[@]+"${cost[@]}"} > "$dir/stdout.log" 2>&1
  [[ -f "$dir/results/DDQN/scenario-score.txt" ]] || { echo "no score in $dir" >&2; exit 1; }
  del=(); [[ "$KEEP_CSV" == 0 ]] && del=(--delete-csv)
  python "$EXP_DIR/scripts/pack_run.py" "$dir/results" ${del[@]+"${del[@]}"}
  gzip -f "$dir/train_ddqn.log"
)

echo "[ddqn] $NAME: ${POLICIES[*]}"
pids=()
for p in "${POLICIES[@]}"; do
  while (( $(jobs -rp | wc -l) >= ${SLURM_CPUS_PER_TASK:-1} )); do sleep 2; done
  run_policy "$p" & pids+=($!)
done
rc=0; for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
[[ $rc == 0 ]] || die "$NAME: at least one policy failed (see outputs/status/ddqn/ and stdout.log)"

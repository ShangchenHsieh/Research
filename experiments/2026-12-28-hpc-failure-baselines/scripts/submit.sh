#!/usr/bin/env bash
# Submit all jobs: prep -> (DDQN array, baseline array) -> analysis. Run on the login node.
# Submitting again is safe: finished runs are skipped. Usage: bash scripts/submit.sh [--dry-run]
set -euo pipefail
source "$(dirname "$0")/../config.sh"; source "$EXP_DIR/scripts/lib.sh"
DRY=0; [[ "${1:-}" == --dry-run ]] && DRY=1

[[ -n "$MAIL_USER" ]] || die "MAIL_USER is empty: echo 'MAIL_USER=you@sjsu.edu' > $EXP_DIR/config.local.sh"
[[ -f "$TRACE/parameters.json" ]] || die "trace missing: $TRACE"
missing=0
for (( i = 0; i < $(count_ddqn); i++ )); do
  task_ddqn "$i"
  for (( u = 0; u < N; u++ )); do
    [[ -f "$MODEL/agent_model_$u.weights.h5" && -f "$MODEL/agent_state_$u.npz" ]] && continue
    [[ "$SCEN" == "${SCENARIOS[0]}" ]] && echo "missing: agent $u in $MODEL"
    missing=$(( missing + 1 )); break
  done
done
[[ $missing == 0 ]] || die "$missing of $(count_ddqn) DDQN tasks have no complete trained agents (set SOURCE_S0 / SOURCE_S1 in config.local.sh)"
[[ -x "$ENV_PREFIX/bin/python" ]] || die "environment missing: $ENV_PREFIX"
echo "Design: scenarios ${SCENARIOS[*]} | N ${N_LIST[*]} | seeds ${SEEDS[*]} | DDQN policies ${POLICIES[*]} | cost $COST"
echo "Tasks: 1 prep, $(count_ddqn) DDQN (x ${#POLICIES[@]} policies), $(count_baseline) baseline, 1 analysis. Trained agents: found."

S="$EXP_DIR/scripts/slurm"
sub() { if [[ $DRY == 1 ]]; then echo "sbatch $*" >&2; echo "<job>"; else local j; j=$(sbatch "$@"); echo "${j%%;*}"; fi; }
COMMON=(--parsable --partition="$PARTITION" ${ACCOUNT_OPT[@]+"${ACCOUNT_OPT[@]}"} --export=ALL,EXP_DIR="$EXP_DIR"
        --kill-on-invalid-dep=yes --mail-user="$MAIL_USER")
[[ $DRY == 1 ]] || mkdir -p "$OUT/logs"
J_PREP=$(sub "${COMMON[@]}" --mail-type=FAIL --time="$T_PREP" --cpus-per-task="$CPUS_PREP" --mem="$MEM_PREP" \
  --output="$OUT/logs/%x-%j.out" "$S/prep.sbatch")
J_DDQN=$(sub "${COMMON[@]}" --mail-type=NONE --time="$T_DDQN" --cpus-per-task="$CPUS_DDQN" --mem="$MEM_DDQN" \
  --array="0-$(( $(count_ddqn) - 1 ))%$ARRAY_MAX_PARALLEL" --dependency=afterok:"$J_PREP" \
  --output="$OUT/logs/%x-%A_%a.out" "$S/ddqn_array.sbatch")
J_BASE=$(sub "${COMMON[@]}" --mail-type=NONE --time="$T_BASELINE" --cpus-per-task="$CPUS_BASELINE" --mem="$MEM_BASELINE" \
  --array="0-$(( $(count_baseline) - 1 ))%$ARRAY_MAX_PARALLEL" --dependency=afterok:"$J_PREP" \
  --output="$OUT/logs/%x-%A_%a.out" "$S/baseline_array.sbatch")
J_ANA=$(sub "${COMMON[@]}" --mail-type=END,FAIL --time="$T_ANALYZE" --mem="$MEM_ANALYZE" \
  --dependency=afterany:"$J_DDQN":"$J_BASE" --output="$OUT/logs/%x-%j.out" "$S/analyze.sbatch")
[[ $DRY == 1 ]] && { echo "Dry run: nothing submitted."; exit 0; }
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) code=$(git -C "$REPO_ROOT" rev-parse --short HEAD) prep=$J_PREP ddqn=$J_DDQN baseline=$J_BASE analyze=$J_ANA" | tee -a "$OUT/jobs.env"
echo "Watch: squeue -u \$USER   Result: $OUT/summary/summary.md"

#!/usr/bin/env bash
# Submit the min-stay test with Slurm: one array (one task per cost, N, seed), then the comparison job.
# Run on the login node. Resubmitting is safe: finished tasks are skipped.
#
# Usage: bash scripts/submit.sh [--dry-run]
set -euo pipefail
source "$(dirname "$0")/../config.sh"
source "$EXP_DIR/scripts/lib.sh"
DRY=0; [[ "${1:-}" == --dry-run ]] && DRY=1

[[ -n "$MAIL_USER" ]] || die "MAIL_USER is empty: echo 'MAIL_USER=you@sjsu.edu' > $EXP_DIR/config.local.sh"
[[ -d "$TRACE" ]] || die "trace missing: $TRACE"

# Pre-flight: the trained agents of every task must exist (they are not in git).
missing=0
for (( i = 0; i < $(count_tasks); i++ )); do
  task_def "$i"
  [[ -f "$MODEL/agent_model_0.weights.h5" ]] || { echo "missing: $MODEL"; missing=$(( missing + 1 )); }
done
[[ $missing == 0 ]] || die "$missing of $(count_tasks) trained-agent folders missing in $SOURCE_OUT (set SOURCE_OUT to an extracted tarball?)"
echo "Pre-flight: $(count_tasks) trained-agent folders found in $SOURCE_OUT"
[[ $DRY == 1 ]] || [[ -x "$ENV_PREFIX/bin/python" ]] || die "environment missing: $ENV_PREFIX"

mkdir -p "$OUT/logs"
S="$EXP_DIR/scripts/slurm"
COMMON=(--parsable --partition="$PARTITION" ${ACCOUNT_OPT[@]+"${ACCOUNT_OPT[@]}"}
        --export=ALL,EXP_DIR="$EXP_DIR" --kill-on-invalid-dep=yes --mail-user="$MAIL_USER" --mail-type=NONE)
ARR="--array=0-$(( $(count_tasks) - 1 ))%$ARRAY_MAX_PARALLEL"

if [[ $DRY == 1 ]]; then
  echo "sbatch --job-name=hosim-minstay --time=$T_TEST --cpus-per-task=$CPUS_TEST --mem=$MEM_TEST $ARR $S/minstay_array.sbatch"
  echo "sbatch --job-name=hosim-minstay-compare --time=$T_COMPARE --mem=8G --mail-type=END,FAIL --dependency=afterany:<array> $S/compare.sbatch"
  exit 0
fi
echo "# submitted $(date -u +%Y-%m-%dT%H:%M:%SZ) code $(git -C "$REPO_ROOT" rev-parse --short HEAD) min_stay=$MIN_STAY source=$SOURCE_OUT" >> "$OUT/jobs.env"
J_ARR=$(sbatch "${COMMON[@]}" --job-name=hosim-minstay --time="$T_TEST" --cpus-per-task="$CPUS_TEST" \
  --mem="$MEM_TEST" "$ARR" --output="$OUT/logs/%x-%A_%a.out" "$S/minstay_array.sbatch"); J_ARR=${J_ARR%%;*}
J_CMP=$(sbatch "${COMMON[@]}" --job-name=hosim-minstay-compare --time="$T_COMPARE" --mem=8G \
  --mail-type=END,FAIL --dependency=afterany:"$J_ARR" --output="$OUT/logs/%x-%j.out" "$S/compare.sbatch"); J_CMP=${J_CMP%%;*}
echo "J_ARR=$J_ARR" | tee -a "$OUT/jobs.env"
echo "J_CMP=$J_CMP" | tee -a "$OUT/jobs.env"
echo
echo "Tasks: $(count_tasks). Watch: squeue -u \$USER   Result at the end: $OUT/summary/compare.md"

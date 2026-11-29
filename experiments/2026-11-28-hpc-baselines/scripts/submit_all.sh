#!/usr/bin/env bash
# Submit the whole run with Slurm dependencies. Run on the login node after 00_setup_login.sh.
#
#   tests ──┬──> train array (DDQN, one task per N) ──> DDQN frozen-test array ──┐
#           └──> baseline array (A3, CHO, SBGH, ideal-SBGH, one task per N) ──────┴──> finalize (push, e-mail)
#
# All dependencies are `afterany`, so a failed stage never leaves later jobs pending forever: each job
# checks its own inputs and fails fast, and finalize always runs and always sends the e-mail.
# Resubmitting is safe: finished tasks are skipped; passed unit tests are not repeated.
#
# Usage: bash scripts/submit_all.sh [--dry-run]
set -euo pipefail
source "$(dirname "$0")/../config.sh"
source "$EXP_DIR/scripts/lib.sh"
DRY=0; [[ "${1:-}" == --dry-run ]] && DRY=1

[[ -n "$MAIL_USER" ]] || die "MAIL_USER is empty: echo 'MAIL_USER=you@sjsu.edu' > $EXP_DIR/config.local.sh"
[[ $DRY == 1 ]] || [[ -x "$ENV_PREFIX/bin/python" ]] || die "run scripts/00_setup_login.sh first"
mkdir -p "$OUT/logs"
S="$EXP_DIR/scripts/slurm"
COMMON=(--parsable --partition="$PARTITION" ${ACCOUNT_OPT[@]+"${ACCOUNT_OPT[@]}"}
        --export=ALL,EXP_DIR="$EXP_DIR" --kill-on-invalid-dep=yes --mail-user="$MAIL_USER" --mail-type=NONE)
LOG1="$OUT/logs/%x-%j.out"     # single job
LOGA="$OUT/logs/%x-%A_%a.out"  # array task

submit() {  # submit <var> <sbatch args...>; stores the job id in <var>
  local var=$1; shift
  if [[ $DRY == 1 ]]; then
    printf -v "$var" '%s' "DRY_$var"; echo "sbatch ${*}"
  else
    local id; id=$(sbatch "${COMMON[@]}" "$@"); id=${id%%;*}
    printf -v "$var" '%s' "$id"; echo "$var=$id" | tee -a "$OUT/jobs.env"
  fi
}
dep() {  # dep <id>...: afterany dependency on the non-empty ids
  local ids=() i; for i in "$@"; do [[ -n "$i" ]] && ids+=("$i"); done
  [[ ${#ids[@]} -gt 0 ]] && { local IFS=:; echo "--dependency=afterany:${ids[*]}"; }
  true
}
arr() { echo "--array=0-$(( $1 - 1 ))%$ARRAY_MAX_PARALLEL"; }

[[ $DRY == 1 ]] || echo "# submitted $(date -u +%Y-%m-%dT%H:%M:%SZ) code $(git -C "$REPO_ROOT" rev-parse --short HEAD)" >> "$OUT/jobs.env"
J_TESTS=""
if is_ok tests python; then echo "tests: already ok, not resubmitted"; else
  submit J_TESTS --job-name=hosim-tests --time="$T_TESTS" --cpus-per-task=2 --mem=8G --output="$LOG1" "$S/tests.sbatch"
fi
submit J_TRAIN --job-name=hosim-train --time="$T_TRAIN" --cpus-per-task="$CPUS_TRAIN" --mem="$MEM_TRAIN" \
  "$(arr "$(count_train)")" --output="$LOGA" $(dep "$J_TESTS") "$S/train_array.sbatch"
submit J_DTEST --job-name=hosim-ddqntest --time="$T_DDQN_TEST" --cpus-per-task="$CPUS_TRAIN" --mem="$MEM_TRAIN" \
  "$(arr "$(count_ddqntest)")" --output="$LOGA" $(dep "$J_TRAIN") "$S/ddqn_test_array.sbatch"
submit J_BASE --job-name=hosim-baseline --time="$T_BASELINE" --cpus-per-task="$CPUS_BASELINE" --mem="$MEM_BASELINE" \
  "$(arr "$(count_baseline)")" --output="$LOGA" $(dep "$J_TESTS") "$S/baseline_array.sbatch"
# Only this job sends mail. It exits 1 if any task failed, so Slurm's subject says FAILED.
submit J_FIN --job-name=hosim-finalize --time="$T_FINAL" --mem=8G --output="$LOG1" \
  --mail-type=END,FAIL $(dep "$J_DTEST" "$J_BASE") "$S/finalize.sbatch"

echo
echo "Tasks: train $(count_train), DDQN frozen test $(count_ddqntest), baseline $(count_baseline)."
echo "Watch: squeue -u \$USER     Logs: $OUT/logs/     Report at the end: $OUT/summary/pipeline-report.txt"

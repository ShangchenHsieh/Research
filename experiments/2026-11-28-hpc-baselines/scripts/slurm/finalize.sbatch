#!/usr/bin/env bash
#SBATCH --job-name=hosim-finalize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
# Stage 5. Runs after all other stages end, whatever the result (afterany).
#   1. Checks every expected task for an "ok" status (MISSING = never ran or was killed, e.g. time limit).
#   2. Summarizes all finished runs (tables, plots), also when some tasks failed.
#   3. Packs all outputs into a tarball (MAKE_TARBALL=1).
#   4. Commits the selected results to a new branch and pushes it (publish_results.sh).
#   5. E-mail: Slurm mails this job's END/FAIL state. The job exits 1 when any task failed, so the
#      subject says FAILED. If the node has `mail`, the full report is mailed too.
set -uo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
use_env
mkdir -p "$OUT/summary"
REPORT="$OUT/summary/pipeline-report.txt"
exec > >(tee "$REPORT") 2>&1

echo "Corrected-baseline run report, $(date -u +%Y-%m-%dT%H:%M:%SZ), host $(hostname)"
echo "Code: $(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
[[ -f "$OUT/jobs.env" ]] && cat "$OUT/jobs.env"
echo

# 1. Expected tasks
n_bad=0; shown=0
check() {  # check <stage> <name>; lists at most 10 problems per stage
  local f="$OUT/status/$1/$2.json" what=""
  if [[ ! -f "$f" ]]; then what="MISSING"; elif ! grep -q '"state": "ok"' "$f"; then what="FAILED "; fi
  [[ -z "$what" ]] && return 0
  n_bad=$((n_bad + 1)); shown=$((shown + 1))
  [[ $shown -le 10 ]] && echo "  $what $1/$2"
  true
}
echo "Task check (problems first, at most 10 per stage; MISSING = never ran or was killed):"
shown=0; check tests python
for stage in train ddqntest baseline; do
  n=$("count_$stage"); ok=0; shown=0
  for ((i = 0; i < n; i++)); do
    "task_$stage" "$i"
    if is_ok "$stage" "$NAME"; then ok=$((ok + 1)); else check "$stage" "$NAME"; fi
  done
  [[ $shown -gt 10 ]] && echo "  ... and $((shown - 10)) more in $stage"
  echo "  $stage: $ok/$n ok"
done
echo "Logs: $OUT/logs/"
if command -v sacct > /dev/null && [[ -f "$OUT/jobs.env" ]]; then
  ids=$(grep -v '^#' "$OUT/jobs.env" | grep -o '[0-9]\+$' | paste -sd, -)
  [[ -n "$ids" ]] && sacct -X -j "$ids" -o JobID%20,JobName%18,State%14,Elapsed,MaxRSS,ExitCode > "$OUT/summary/sacct.txt" 2>&1
fi

# 2. Provenance and summary
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "code: $(git -C "$REPO_ROOT" rev-parse HEAD) ($(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD))"
  git -C "$REPO_ROOT" status --short -- 5g-handover-sim experiments | sed 's/^/dirty: /'
  for c in "${REQUIRED_COMMITS[@]}"; do
    git -C "$REPO_ROOT" merge-base --is-ancestor "$c" HEAD 2>/dev/null && echo "fix $c: present" || echo "fix $c: MISSING"
  done
  echo "python: $(python -c 'import sys, tensorflow as tf, keras, pandas, numpy; print(sys.version.split()[0], "tf", tf.__version__, "keras", keras.__version__, "pandas", pandas.__version__, "numpy", numpy.__version__)' 2>/dev/null)"
  echo "trace: $TRACE ($(find "$TRACE" -name traces.csv | wc -l) traces)"
  echo "design: N=${N_LIST[*]} seeds=${TRAIN_SEEDS[*]} costs=${COSTS[*]} episodes=$EPISODES stride=$TRAIN_STRIDE"
} > "$OUT/summary/provenance.txt"
echo
python "$EXP_DIR/scripts/summarize_results.py" --outputs "$OUT" --out "$OUT/summary" || { echo "summary FAILED"; n_bad=$((n_bad + 1)); }

# 3. Tarball
TARBALL=""
if [[ "$MAKE_TARBALL" == 1 ]]; then
  mkdir -p "$TARBALL_DIR"
  TARBALL="$TARBALL_DIR/hpc-baselines-full-$(date +%Y%m%d-%H%M).tar.gz"
  if tar -C "$EXP_DIR" -czf "$TARBALL" outputs; then
    echo "Tarball: $TARBALL ($(du -h "$TARBALL" | cut -f1))"
  else
    echo "Tarball FAILED"; n_bad=$((n_bad + 1)); TARBALL=""
  fi
fi

# 4. Publish
echo
bash "$EXP_DIR/scripts/publish_results.sh"; prc=$?
case $prc in
  0) PUSH="pushed branch $(cat "$OUT/.published-branch")" ;;
  2) PUSH="committed locally; push failed (no internet on the compute node?). Run scripts/publish_results.sh on the login node." ;;
  *) PUSH="publish FAILED (exit $prc); see the report"; n_bad=$((n_bad + 1)) ;;
esac
echo "Publish: $PUSH"

# 5. Mail
STATE=OK; [[ $n_bad -gt 0 ]] && STATE="FAILED ($n_bad problems)"
echo; echo "Run state: $STATE"
if [[ -n "$MAIL_USER" ]] && command -v mail > /dev/null; then
  { cat "$REPORT"; echo; echo "Summary: $OUT/summary/summary.md"; [[ -n "$TARBALL" ]] && echo "Tarball: $TARBALL"; } \
    | mail -s "[hosim HPC] corrected baselines: $STATE" "$MAIL_USER" && echo "Report mailed to $MAIL_USER" \
    || echo "mail command failed; Slurm END/FAIL mail only"
else
  echo "No 'mail' command (or MAIL_USER empty): Slurm END/FAIL mail only"
fi
[[ $n_bad -eq 0 ]]

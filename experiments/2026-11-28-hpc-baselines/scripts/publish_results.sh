#!/usr/bin/env bash
# Commit the selected outputs (scripts/select_for_git.py) to a new results branch and push it.
# The code branch of this clone is not changed: the commit is made in a temporary git worktree.
# finalize.sbatch calls it. If the compute node has no internet, run it again on the login node:
#   bash scripts/publish_results.sh [branch-name]
# Prints the branch name on success. Exit codes: 0 pushed, 2 committed but push failed, 1 other error.
set -euo pipefail
source "$(dirname "$0")/../config.sh"
source "$EXP_DIR/scripts/lib.sh"
use_env

BRANCH="${1:-$RESULTS_BRANCH_PREFIX-$(date +%Y%m%d-%H%M)}"
REL_OUT="${OUT#"$REPO_ROOT"/}"
mkdir -p "$SW_DIR/tmp"
TMP="$(mktemp -d "$SW_DIR/tmp/hosim-publish.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
WT="$TMP/worktree"
LIST="$TMP/files.txt"

python "$EXP_DIR/scripts/select_for_git.py" --outputs "$OUT" --list "$LIST" \
  --max-file-mb "$GIT_MAX_FILE_MB" --max-total-mb "$GIT_MAX_TOTAL_MB"

if ! git -C "$REPO_ROOT" rev-parse --verify --quiet "refs/heads/$BRANCH" > /dev/null; then
  git -C "$REPO_ROOT" worktree prune
  git -C "$REPO_ROOT" worktree add -q -b "$BRANCH" "$WT" HEAD
  mkdir -p "$WT/$REL_OUT"
  tar -C "$OUT" -cf - -T "$LIST" | tar -C "$WT/$REL_OUT" -xf -
  git -C "$WT" add -f -- "$REL_OUT"
  git -C "$WT" commit -q -m "results: corrected baselines and DDQN on the Zenodo trace ($(basename "$BRANCH"))" \
    -m "Code commit: $(git -C "$REPO_ROOT" rev-parse --short HEAD). Files selected by scripts/select_for_git.py; weights, time series and raw traces are in the tarball."
  git -C "$REPO_ROOT" worktree remove --force "$WT"
fi

if git -C "$REPO_ROOT" push -u "$GIT_REMOTE" "$BRANCH"; then
  echo "$BRANCH" > "$OUT/.published-branch"
  echo "[publish] pushed $BRANCH"
else
  echo "[publish] commit is on local branch $BRANCH; push failed. On the login node run:"
  echo "          git -C $REPO_ROOT push -u $GIT_REMOTE $BRANCH"
  exit 2
fi

#!/usr/bin/env bash
# Step 0. Run ONCE on the login node (it needs internet). Installs nothing system-wide; all goes to $SW_DIR.
#   1. Checks the host tools (bash >= 4, curl, tar, git, Slurm).
#   2. Installs micromamba and one Python 3.12 environment with requirements-hpc.txt
#      (TF 2.16.1, Keras 3.3.3, pandas 2.2.2, NumPy 1.26.4, matplotlib 3.8.4, pytest), plus git.
#   3. Checks the trace (160 traces.csv). Rebuilds parameters.json if it is missing.
#   4. Checks the code commit (bug-fix commits present), the e-mail setting, git push access; prints `sinfo`.
# Usage: bash scripts/00_setup_login.sh
set -euo pipefail
source "$(dirname "$0")/../config.sh"
source "$EXP_DIR/scripts/lib.sh"
mkdir -p "$SW_DIR/bin"

# ---- 1. Host tools ----
(( BASH_VERSINFO[0] >= 4 )) || die "bash >= 4 needed (found $BASH_VERSION)"
for t in curl tar bzip2 gzip sbatch squeue; do command -v "$t" > /dev/null || die "'$t' not found on the login node"; done
echo "[setup] host: bash $BASH_VERSION; git: $(git --version 2>/dev/null || echo 'none (the environment provides one)')"

# ---- 2. Python environment ----
if [[ ! -x "$MAMBA" ]]; then
  echo "[setup] installing micromamba into $SW_DIR/bin"
  curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$SW_DIR" bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$SW_DIR/mamba-root"
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  echo "[setup] creating $ENV_PREFIX (Python 3.12, git)"
  "$MAMBA" create -y -p "$ENV_PREFIX" -c conda-forge --override-channels python=3.12 pip git
fi
"$ENV_PREFIX/bin/python" -m pip install --quiet --upgrade pip
"$ENV_PREFIX/bin/python" -m pip install --quiet -r "$EXP_DIR/requirements-hpc.txt"
use_env
python -c "import sys, tensorflow as tf, keras, pandas, numpy, matplotlib, pytest; print('[setup] python', sys.version.split()[0], 'tf', tf.__version__, 'keras', keras.__version__, 'pandas', pandas.__version__, 'numpy', numpy.__version__, 'matplotlib', matplotlib.__version__)"

# ---- 3. Trace ----
n_traces=$(find "$TRACE" -name traces.csv 2>/dev/null | wc -l)
[[ "$n_traces" -eq 160 ]] || die "found $n_traces traces.csv under $TRACE, need 160. Copy the dataset from the Mac (README)."
if [[ ! -f "$TRACE/parameters.json" ]]; then
  echo "[setup] $TRACE/parameters.json missing: rebuilding it from the traces"
  python "$REPO_ROOT/experiments/2026-11-01/scripts/make_parameters_json.py" --dataset "$TRACE" \
    --out "$TRACE/parameters.json" --provenance "$SW_DIR/parameters.provenance.md" > /dev/null
fi
echo "[setup] trace: $n_traces traces, $(python -c "import json,sys; p=json.load(open(sys.argv[1])); print('nUEs', p['nUEs'], 'simTime', p['simTime'], 'interval', p['interval'])" "$TRACE/parameters.json")"

# ---- 4. Code, mail, git, partitions ----
echo "[setup] code: $(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$REPO_ROOT" rev-parse --short HEAD)"
for c in "${REQUIRED_COMMITS[@]}"; do
  git -C "$REPO_ROOT" merge-base --is-ancestor "$c" HEAD 2>/dev/null \
    && echo "[setup] fix commit $c: present" \
    || echo "[setup] WARNING: fix commit $c is NOT in this checkout; the baselines would miss that fix"
done
[[ -n "$MAIL_USER" ]] || echo "[setup] WARNING: MAIL_USER is empty. Put MAIL_USER=... in $EXP_DIR/config.local.sh"
git -C "$REPO_ROOT" ls-remote --exit-code "$GIT_REMOTE" HEAD > /dev/null \
  && echo "[setup] git remote '$GIT_REMOTE' reachable" \
  || echo "[setup] WARNING: cannot reach git remote '$GIT_REMOTE'; results cannot be pushed (README, 'GitHub access')"
git -C "$REPO_ROOT" config user.email > /dev/null || echo "[setup] WARNING: git user.email not set (needed for the results commit)"
command -v mail > /dev/null && echo "[setup] 'mail' found: the full report is mailed too" \
  || echo "[setup] no 'mail' command: you get Slurm's END/FAIL e-mail only"
sinfo -o "%P %l %D %c %m" || true
echo "[setup] done. Next: bash scripts/submit_all.sh --dry-run, then bash scripts/submit_all.sh"

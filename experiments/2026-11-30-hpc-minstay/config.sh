# Configuration for the min-stay test on the SJSU CoE HPC (spartan03).
# The trained DDQN agents of a finished run are loaded and tested again as a frozen greedy policy,
# with a minimum stay on the serving gNB. No training. Every script sources this file.
# Personal values (e-mail) go in config.local.sh, which is not committed.

# ---- Paths (absolute; derived from this file's location) ----
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
SRC="$REPO_ROOT/5g-handover-sim/handover-simulator/src"
OUT="$EXP_DIR/outputs"                                                     # gitignored
TRACE="${TRACE:-$REPO_ROOT/dataset-5g-hetnet-handover-evaluation/dataset}"  # Zenodo trace (same as the source run)

# The finished run that has the trained agents (train/results/DDQN/train_results), the frozen test
# without min stay (test-frozen/) and the baselines. Override with SOURCE_OUT=... for an extracted tarball.
SOURCE_OUT="${SOURCE_OUT:-$REPO_ROOT/experiments/2026-11-28-hpc-baselines/outputs}"

SW_DIR="${SW_DIR:-$HOME/hosim-sw}"
ENV_PREFIX="$SW_DIR/env"          # from 2026-11-28-hpc-baselines/scripts/00_setup_login.sh

# ---- Run design ----
N_LIST=($(seq 1 20))
TRAIN_SEEDS=(0)                   # seeds of the source run whose agents are loaded
COSTS=(latency interruption)      # must match the source run; see 2026-11-28-hpc-baselines/config.sh
HO_INTERRUPTION=0.020
MIN_STAY=10                       # intervals on the serving gNB before the next handover; 10 x 0.1 s = 1 s

# ---- Slurm ----
PARTITION="${PARTITION:-nodes}"   # spartan03 has no "compute" partition (2026-11-29)
ACCOUNT_OPT=()
T_TEST=06:00:00                   # one N; the seed-0 frozen test took at most 43 min
T_COMPARE=01:00:00
CPUS_TEST=2
MEM_TEST=8G
ARRAY_MAX_PARALLEL=20

# ---- Notification ----
MAIL_USER="${MAIL_USER:-}"        # set in config.local.sh

if [[ -f "$EXP_DIR/config.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "$EXP_DIR/config.local.sh"
fi

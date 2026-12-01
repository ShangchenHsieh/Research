# Settings for the min-stay sweep (frozen seed-0 DDQN, no retraining). Sourced by every script.
# Personal settings (MAIL_USER, overrides) go in config.local.sh (not in git).

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
SRC="$REPO_ROOT/5g-handover-sim/handover-simulator/src"
OUT="$EXP_DIR/outputs"                                                     # gitignored
TRACE="${TRACE:-$REPO_ROOT/dataset-5g-hetnet-handover-evaluation/dataset}"  # Zenodo trace (same as the source run)
SOURCE_OUT="${SOURCE_OUT:-$REPO_ROOT/experiments/2026-11-28-hpc-baselines/outputs}"  # trained agents, baselines
PREV_COMPARE="${PREV_COMPARE:-$REPO_ROOT/experiments/2026-11-30-hpc-minstay/outputs/summary/compare.csv}"  # 1 s run
SW_DIR="${SW_DIR:-$HOME/hosim-sw}"
ENV_PREFIX="$SW_DIR/env"          # from 2026-11-28-hpc-baselines/scripts/00_setup_login.sh

# Design: 4 holds x 5 N x 1 cost x 1 seed = 20 tasks.
MIN_STAYS=(10 20 50 100)          # intervals on the serving gNB before the next handover; x 0.1 s = 1, 2, 5, 10 s
N_LIST=(4 8 12 16 20)
TRAIN_SEEDS=(0)                   # seeds of the source run whose agents are loaded
COSTS=(interruption)              # must exist in the source run
HO_INTERRUPTION=0.020
INTERVAL=0.1                      # trace interval (s)
RETURN_WINDOW=10                  # s; extra metric: share of handovers that go back to the previous gNB within this time

PARTITION="${PARTITION:-nodes}"   # spartan03 has no "compute" partition (2026-11-29)
ACCOUNT_OPT=()
T_TEST=06:00:00                   # one task; the 1 s min-stay test took at most ~45 min
T_COMPARE=01:00:00
CPUS_TEST=2
MEM_TEST=8G
ARRAY_MAX_PARALLEL=20
MAIL_USER="${MAIL_USER:-}"        # set in config.local.sh

if [[ -f "$EXP_DIR/config.local.sh" ]]; then
  source "$EXP_DIR/config.local.sh"
fi

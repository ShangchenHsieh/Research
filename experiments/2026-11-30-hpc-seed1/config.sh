# Configuration for the DDQN seed-1 run on the SJSU CoE HPC (copy of 2026-11-28-hpc-baselines).
# One trace (Zenodo, 20 UEs x 8 gNBs x 1000 s). For each N: train the DDQN, then run every algorithm.
# Every script sources this file. Change values here, not in the scripts.
# Personal values (e-mail) go in config.local.sh, which is not committed.

# ---- Paths (absolute; derived from this file's location) ----
EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
SRC="$REPO_ROOT/5g-handover-sim/handover-simulator/src"
OUT="$EXP_DIR/outputs"                                                     # gitignored
TRACE="${TRACE:-$REPO_ROOT/dataset-5g-hetnet-handover-evaluation/dataset}"  # Zenodo trace, copied from the Mac

# Software lives outside the repo, so a new clone does not delete it.
SW_DIR="${SW_DIR:-$HOME/hosim-sw}"
MAMBA="$SW_DIR/bin/micromamba"
ENV_PREFIX="$SW_DIR/env"          # Python 3.12 + requirements-hpc.txt

# ---- Run design ----
N_LIST=($(seq 1 20))              # numbers of UEs, as in the paper's Figs. 7-9 [paper, Sec. V]
TRAIN_SEEDS=(1)                   # DDQN seed(s); seed 0 ran in 2026-11-28-hpc-baselines
# Handover cost; each value is one full run of ALL algorithms (A3, CHO, SBGH, ideal-SBGH, DDQN):
#   latency      released code / paper: +20 ms on the handover row's mean latency; throughput unchanged
#   interruption no data for HO_INTERRUPTION s: handover row throughput x (1 - T/0.1 s), latency + 2 ms;
#                the DDQN reward uses the reduced throughput (utils.apply_penalty)
COSTS=(latency interruption)
HO_INTERRUPTION=0.020             # interruption time (s), only for COSTS=interruption
EPISODES=900                      # paper schedule [paper, Sec. V-A]
TRAIN_STRIDE=100

# Commits that the run must contain, so that the baselines have the bug fixes (warning if missing).
#   d7d5603  fix(sim): CHO FR2 TTT = 2 x TTT (Table 6); DDQN rows without a gNB  (branch fix/cho-ttt-and-no-cell-row)
#   ae78a40  fix(sim): DDQN input bins, paper schedule, handover cost options, handover metrics
REQUIRED_COMMITS=(ae78a40 d7d5603)

# ---- Slurm ----
# Check partition names and limits with `sinfo` before the first submit.
PARTITION="${PARTITION:-nodes}"   # spartan03 has no "compute" partition (2026-11-29)
ACCOUNT_OPT=()                    # e.g. (--account=myaccount) if the cluster needs one
T_TESTS=02:00:00
T_TRAIN=12:00:00                  # DDQN train + online test, one N (Mac M4: N=20 took 38 min)
T_DDQN_TEST=06:00:00              # DDQN frozen test, one N
T_BASELINE=12:00:00               # A3, CHO, SBGH, ideal-SBGH, one N
T_FINAL=04:00:00
CPUS_TRAIN=2
CPUS_BASELINE=8
MEM_TRAIN=8G
MEM_BASELINE=16G
ARRAY_MAX_PARALLEL=20             # at most this many tasks of one array run at once

# ---- Results ----
GIT_REMOTE="${GIT_REMOTE:-origin}"
RESULTS_BRANCH_PREFIX="results/hpc-seed1"
GIT_MAX_FILE_MB=25                # larger files go only into the tarball
GIT_MAX_TOTAL_MB=800              # publish stops if the selection is larger
MAKE_TARBALL=1                    # all outputs (also weights and per-interval CSVs) as .tar.gz
TARBALL_DIR="${TARBALL_DIR:-$HOME/hosim-results}"   # outside the repo; copy it to the Mac with scp

# ---- Notification ----
MAIL_USER="${MAIL_USER:-}"        # set in config.local.sh

if [[ -f "$EXP_DIR/config.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "$EXP_DIR/config.local.sh"
fi

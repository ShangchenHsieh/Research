# Settings for the baselines with and without the base paper's cell failure. Sourced by every script.
# Personal settings (MAIL_USER, overrides) go in config.local.sh (not in git).

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../.." && pwd)"
SRC="$REPO_ROOT/5g-handover-sim/handover-simulator/src"
OUT="${OUT:-$EXP_DIR/outputs}"                                             # gitignored
TRACE="${TRACE:-$REPO_ROOT/dataset-5g-hetnet-handover-evaluation/dataset}"  # Zenodo trace; only read
FAULT_ROOT="${FAULT_ROOT:-$OUT/traces}"                                    # faulted copies of the trace
SW_DIR="${SW_DIR:-$HOME/hosim-sw}"
ENV_PREFIX="${ENV_PREFIX:-$SW_DIR/env}"   # from 2026-11-28-hpc-baselines/scripts/00_setup_login.sh

# Trained agents: outputs/ folder of the run that trained each seed (weights are on the cluster, not in git).
SOURCE_S0="${SOURCE_S0:-$REPO_ROOT/experiments/2026-11-28-hpc-baselines/outputs}"
SOURCE_S1="${SOURCE_S1:-$REPO_ROOT/experiments/2026-11-30-hpc-seed1/outputs}"

# ---- Design ----
# normal = unchanged trace; faultT = the two right-side FR2 cells fail T s after the start.
# The paper's experiments: fault0 (malfunction) and fault300 (delayed malfunction, shown for 10 UEs).
SCENARIOS=(normal fault0 fault300)
N_LIST=(4 8 10 12 16 20)
SEEDS=(0 1)
# DDQN rules. online = keeps learning during the test (the paper's protocol); frozen = greedy, no learning.
# hold = minimum stay in 0.1 s intervals: 10 = 1 s.
POLICIES=(online-hold0 online-hold10 online-hold20 online-hold50 online-hold100
          frozen-hold0 frozen-hold10 frozen-hold20 frozen-hold50 frozen-hold100)
COST=interruption                 # handover cost of the runs and of the agents' training
HO_INTERRUPTION=0.020
INTERVAL=0.1

# ---- Failure model (Rua-Estevez et al., OJCOMS 2026, Sec. V-B) ----
FAULT_CELLS=(2:200,50,3 3:200,-50,3)   # trace folder:x,y,z. The position is checked against the trace.
FAULT_LOSS=(0.99 1.00)            # share of packets lost, uniform per row (distribution: our assumption)
FAULT_LATENCY=(10 15)             # latency factor, uniform per row (distribution: our assumption)
FAULT_SEED=0

# ---- Slurm ----
PARTITION="${PARTITION:-nodes}"
ACCOUNT_OPT=()
T_PREP=01:00:00;     CPUS_PREP=2;     MEM_PREP=8G
T_DDQN=12:00:00;     CPUS_DDQN=5;     MEM_DDQN=40G    # one task runs its policies 5 at a time, 1 CPU each
T_BASELINE=12:00:00; CPUS_BASELINE=8; MEM_BASELINE=16G
T_ANALYZE=02:00:00;  MEM_ANALYZE=16G
ARRAY_MAX_PARALLEL=12
KEEP_CSV=0                        # 0: keep series.npz and delete the per-UE/per-gNB CSVs of each finished run
MAIL_USER="${MAIL_USER:-}"        # set in config.local.sh

if [[ -f "$EXP_DIR/config.local.sh" ]]; then
  source "$EXP_DIR/config.local.sh"
fi

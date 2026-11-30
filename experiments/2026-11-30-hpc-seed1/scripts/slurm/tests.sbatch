#!/usr/bin/env bash
#SBATCH --job-name=hosim-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Stage 1. The simulator's Python unit tests on a compute node: tests/ (TF stubs) and tests_tf/ (real TF).
# The other stages do not start their work unless this passes.
# Partition, time, CPUs, memory, log path and mail come from submit_all.sh.
set -euo pipefail
source "$EXP_DIR/config.sh"
source "$EXP_DIR/scripts/lib.sh"
status_begin tests python
use_env
cd "$REPO_ROOT/5g-handover-sim/handover-simulator"
python -m pytest -q -p no:cacheprovider tests
python -m pytest -q -p no:cacheprovider tests_tf
echo "[tests] ok"

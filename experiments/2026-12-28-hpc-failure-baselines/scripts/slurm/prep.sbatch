#!/usr/bin/env bash
#SBATCH --job-name=hosim-fail-prep
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Unit tests of the failure model and the metrics, then the faulted copies of the trace. The arrays need this job.
set -euo pipefail
source "$EXP_DIR/config.sh"; source "$EXP_DIR/scripts/lib.sh"
T0=$(date +%s); trap 'status_write prep prep $? $T0' EXIT
use_env "${SLURM_CPUS_PER_TASK:-1}"
python -m pytest -q -p no:cacheprovider "$EXP_DIR/tests"
mkdir -p "$FAULT_ROOT"
for s in "${SCENARIOS[@]}"; do
  [[ "$s" == normal ]] && continue
  python "$EXP_DIR/scripts/make_fault_trace.py" --trace "$TRACE" --out "$FAULT_ROOT/$s" --fault-time "${s#fault}" \
    --cells "${FAULT_CELLS[@]}" --loss "${FAULT_LOSS[@]}" --latency "${FAULT_LATENCY[@]}" --seed "$FAULT_SEED"
done

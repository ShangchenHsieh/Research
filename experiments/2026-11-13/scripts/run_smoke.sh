#!/usr/bin/env bash
# Smoke test for the A3/CHO handover-latch fix (branch fix/a3-cho-handover-latch).
# Runs the unmodified main.py pipeline on the Zenodo traces with the current source,
# then counts handovers per UE and compares with the 2026-11-01 sweep (unfixed code).
#
# Usage: run_smoke.sh [n_ues=2]
# Env overrides: PY, REPO (5g-handover-sim), DATA (Zenodo dataset), BASE (earlier sweep root), OUT (output root)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$ROOT/experiments/2026-11-01/.venv/bin/python}"
REPO="${REPO:-$ROOT/5g-handover-sim}"
DATA="${DATA:-$ROOT/dataset-5g-hetnet-handover-evaluation/dataset}"
BASE="${BASE:-$ROOT/experiments/2026-11-01/outputs/sweep}"
N="${1:-2}"
NN=$(printf "%02d" "$N")
OUT="${OUT:-$HERE/outputs/smoke}"

mkdir -p "$OUT"
rm -rf "$OUT/nUE-$NN/results"
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git: $(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)"
  git -C "$ROOT" status --short -- "$REPO/handover-simulator/src" | sed 's/^/dirty: /'
  echo "python: $("$PY" -c 'import sys, pandas; print(sys.version.split()[0], "pandas", pandas.__version__)')"
} > "$OUT/provenance.txt"

"$PY" "$ROOT/experiments/2026-11-01/scripts/run_replay.py" \
  --src "$REPO/handover-simulator/src" --dataset "$DATA" --out "$OUT" --n-ues "$N" \
  > "$OUT/nUE-$NN.log" 2>&1

"$PY" "$HERE/scripts/count_handovers.py" --run "$OUT/nUE-$NN" --baseline "$BASE/nUE-$NN" \
  --csv "$OUT/handover_counts_nUE-$NN.csv" | tee "$OUT/handover_counts_nUE-$NN.txt"

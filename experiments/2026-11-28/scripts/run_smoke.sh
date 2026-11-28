#!/usr/bin/env bash
# Smoke tests for branch fix/sim-issues-2026-11-28 (issue list 5g-handover-sim-issues-2026-11-28.md).
#   A. replay, default (released latency cost), 2 UEs x 1000 s   -> must equal 2026-11-13 smoke-clean
#   B. replay, --hoCost interruption --hoInterruption 0.02        -> decisions equal A; cost on handover rows
#   C. DDQN, paper schedule (3 UEs, 5 episodes, stride 100, seed 0), defaults
#   D. DDQN, C + --ho-cost interruption --min-stay 2 --frozen-eval + held-out-trace code path
#   E. DDQN, --load C's model, frozen evaluation
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$ROOT/experiments/2026-11-01/.venv/bin/python}"
PYTF="${PYTF:-$ROOT/experiments/2026-11-01/.venv-tf/bin/python}"
SRC="$ROOT/5g-handover-sim/handover-simulator/src"
DATA="$ROOT/dataset-5g-hetnet-handover-evaluation/dataset"
OUT="$HERE/outputs"
mkdir -p "$OUT"
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git: $(git -C "$ROOT" rev-parse --abbrev-ref HEAD) $(git -C "$ROOT" rev-parse --short HEAD)"
  git -C "$ROOT" status --short -- "$SRC" | sed 's/^/dirty: /'
  echo "python: $("$PY" -c 'import sys, pandas; print(sys.version.split()[0], "pandas", pandas.__version__)')"
  echo "python-tf: $("$PYTF" -c 'import sys, tensorflow, keras; print(sys.version.split()[0], "tf", tensorflow.__version__, "keras", keras.__version__)' 2>/dev/null)"
} > "$OUT/provenance.txt"

run_A() { rm -rf "$OUT/replay-default"
  "$PY" "$ROOT/experiments/2026-11-01/scripts/run_replay.py" --src "$SRC" --dataset "$DATA" \
    --out "$OUT/replay-default" --n-ues 2 > "$OUT/replay-default.log" 2>&1; }
run_B() { rm -rf "$OUT/replay-interruption"
  "$PY" "$HERE/scripts/run_replay_opts.py" --src "$SRC" --dataset "$DATA" --out "$OUT/replay-interruption" \
    --n-ues 2 -- --hoCost interruption --hoInterruption 0.02 > "$OUT/replay-interruption.log" 2>&1; }
run_C() { rm -rf "$OUT/ddqn-default"
  "$PYTF" "$SRC/train_ddqn.py" --trace "$DATA" --out "$OUT/ddqn-default" --n-ues 3 --episodes 5 \
    --train-stride 100 --seed 0 > "$OUT/ddqn-default.stdout" 2>&1; }
run_D() { rm -rf "$OUT/ddqn-options" "$OUT/heldout-stage"
  # Code-path check only: a staged copy (symlinks) of the SAME trace stands in for a held-out realization.
  mkdir -p "$OUT/heldout-stage"; cp "$DATA/parameters.json" "$OUT/heldout-stage/"
  for u in 0 1 2; do ln -s "$DATA/$u" "$OUT/heldout-stage/$u"; done
  "$PYTF" "$SRC/train_ddqn.py" --trace "$DATA" --out "$OUT/ddqn-options" --n-ues 3 --episodes 5 \
    --train-stride 100 --seed 0 --ho-cost interruption --ho-interruption 0.02 --min-stay 2 --frozen-eval \
    --train-trace "$OUT/heldout-stage" > "$OUT/ddqn-options.stdout" 2>&1; }
run_E() { rm -rf "$OUT/ddqn-load"
  "$PYTF" "$SRC/train_ddqn.py" --trace "$DATA" --out "$OUT/ddqn-load" --n-ues 3 --seed 0 --frozen-eval \
    --load "$OUT/ddqn-default/results/DDQN/train_results" > "$OUT/ddqn-load.stdout" 2>&1; }

# Usage: run_smoke.sh [A B C D E]   (default: all, in order; E needs C)
for step in "${@:-A B C D E}"; do
  for s in $step; do echo "[run_smoke] $s"; "run_$s"; done
done

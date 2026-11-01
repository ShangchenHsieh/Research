#!/usr/bin/env bash
# One replay run (called by sweep.sh). Env: PY REPO DATA OUT HERE. Arg: nUEs.
set -u
n=$(printf "%02d" "$1")
if [ -f "$OUT/nUE-$n/wall_time_s.txt" ]; then echo "skip nUE-$n (done)"; exit 0; fi
rm -rf "$OUT/nUE-$n/results"
if "$PY" "$HERE/scripts/run_replay.py" --src "$REPO/handover-simulator/src" --dataset "$DATA" \
     --out "$OUT" --n-ues "$1" > "$OUT/logs/nUE-$n.log" 2>&1; then
  echo "done nUE-$n $(cat "$OUT/nUE-$n/wall_time_s.txt")s"
else
  echo "FAILED nUE-$n (see logs/nUE-$n.log)"
fi

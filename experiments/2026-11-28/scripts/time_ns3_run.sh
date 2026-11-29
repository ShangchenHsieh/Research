#!/usr/bin/env bash
# One ns-3 UE x gNB run in the 5g-handover-sim:arm image, with the Zenodo parameters.json values.
# Writes traces.csv, stdout.txt and timing.txt (wall seconds, peak RSS) to <outdir>.
# Usage: time_ns3_run.sh <outdir> <simTime> <seed> <gnb>
set -euo pipefail
OUTDIR="$1"; SIMTIME="$2"; SEED="$3"; GNB="$4"
mkdir -p "$OUTDIR"
docker run --rm -v "$OUTDIR":/out 5g-handover-sim:arm bash -c "
  t0=\$(date +%s.%N)
  /app/ns-3-dev/build/scratch/network-simulator/ns3.48-sim-optimized \
    --path=/out/ --logging=0 --simTime=$SIMTIME --gnb=$GNB --sc=/app/handover-simulator/scenario/sc.txt \
    --MaxPackets=0 --packetSize=1000 --bitRate=380000000 --seed=$SEED --int=100000 \
    --errorModel=ns3::NrEesmCcT1 --tolerance=1 --speed=10 --trayectoryTime=5 \
    --wp=/app/handover-simulator/waypoints/wp.txt > /out/stdout.txt 2> /out/stderr.txt &
  pid=\$!; peak=0
  while kill -0 \$pid 2>/dev/null; do
    k=\$(awk '/VmHWM/{print \$2}' /proc/\$pid/status 2>/dev/null || echo 0); [ \"\${k:-0}\" -gt \$peak ] && peak=\$k; sleep 1
  done
  wait \$pid; rc=\$?
  t1=\$(date +%s.%N)
  echo \"rc=\$rc wall_s=\$(awk \"BEGIN{print \$t1 - \$t0}\") peak_rss_kb=\$peak simTime=$SIMTIME seed=$SEED gnb=$GNB\" > /out/timing.txt"

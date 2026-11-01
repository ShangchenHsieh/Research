#!/bin/bash
# usage: run1.sh <ue_seed_offset> <gnb> <simTime>
UE=$1; G=$2; T=$3
mkdir -p /out/$UE/$G
start=$(date +%s)
/app/ns-3-dev/build/scratch/network-simulator/ns3.48-sim-optimized \
  --path=/out/$UE/$G/ --logging=0 --simTime=$T --gnb=$G \
  --sc=/app/handover-simulator/scenario/sc.txt --MaxPackets=0 --packetSize=1000 \
  --bitRate=380000000 --seed=$((1234+UE)) --int=100000 --errorModel=ns3::NrEesmCcT1 \
  --tolerance=1 --speed=10 --trayectoryTime=5 --wp=/app/handover-simulator/waypoints/wp.txt > /out/$UE/$G/stdout.log 2>&1
rc=$?
echo "ue=$UE gnb=$G simTime=$T exit=$rc wall_s=$(( $(date +%s)-start ))" | tee -a /out/timing.txt

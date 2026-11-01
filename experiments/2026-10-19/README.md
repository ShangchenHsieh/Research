# 5g-handover-sim helper files (2026-10-19)

- `dockerfile.arm`: copy of the repo's `dockerfile` that builds on Apple Silicon (ARM).
  Only line 80 changes: `pip install -r requirements.txt` is replaced with
  `pip install pandas numpy matplotlib pyyaml scipy`, because the pinned NVIDIA/TensorRT
  and h5py packages have no ARM builds for Ubuntu 24.04's Python 3.12. No TensorFlow in the image.
  Build from the repo folder:
  `docker build --build-arg NS3_BUILD_JOBS=3 -t 5g-handover-sim:arm -f ../5g-handover-sim-tools/dockerfile.arm .`
- `run1.sh`: runs one ns-3 job (one UE, one gNB) with the same arguments `main.py` uses.
  `docker run --rm -v <outdir>:/out -v $PWD/run1.sh:/run1.sh 5g-handover-sim:arm /run1.sh <ue> <gnb> <simTime>`
  The seed is 1234 + ue. Timing goes to `<outdir>/timing.txt`.
- `smoke_replay.py`: runs A3, CHO, SBGH and ideal-SBGH on the first N UEs of the Zenodo traces
  (no ns-3, no TensorFlow). Usage: `python smoke_replay.py <repo>/handover-simulator/src <dataset>/dataset <outdir> <N> <max_time_s>`

Measured on this Mac (Docker: 10 CPUs, 7.6 GB):
- 2 runs in parallel, 100 s simulated: 183 s (mmWave gNB 0) and 107 s (macro gNB 6).
- 10 runs in parallel, 100 s simulated: 232-367 s each. Peak memory for all 10 together: 1.5 GB.
- Output for UE 0 matched the Zenodo dataset exactly (first 100 s, gNBs 0 and 6).

## Outputs from 2026-10-19 (`outputs-2026-10-19/`)
- `ns3-timing/0/{0,6}/`: UE 0 against gNB 0 (mmWave) and gNB 6 (macro), 100 s, two runs in parallel. Matches the Zenodo traces exactly.
  `ns3-timing/timing.txt` holds the wall times.
- `ns3-timing/par/`: 10 parallel runs (UE 1 against all 8 gNBs, plus UE 2 against gNBs 0 and 6), 100 s.
  `timing.txt` holds the wall times and `stats.txt` holds the docker memory samples.
- `replay-smoke-3ue-100s/results/<algorithm>/`: A3, CHO, SBGH and ideal-SBGH replayed on UEs 0–2 of the Zenodo traces, first 100 s.
  Each folder has `ue-restricted/UE-*.csv` (per-phone: serving cell, throughput, latency, handovers), `gnb/GNB-*.csv` and `scenario.csv` (network totals).
- `build-logs/`: the three docker build attempts. The first two failed on ARM pip packages.

## DDQN speed benchmark (`bench_dqn.py`, 2026-10-19, this Mac, TF 2.20 CPU)
Usage: `python bench_dqn.py <repo>/handover-simulator/src`
- `predict()` on one sample, which is how the repo's `act()` calls the network: 14.3 ms
- calling `model(x)` directly on one sample: 0.86 ms. A batch of 100 in one call also takes 0.87 ms.
- `replay(100)` as written, with 200 single-sample predicts plus a fit: about 3.0 s
- Estimated full training as released (900 episodes × 10,000 steps × 10 UEs): about 46 days.
  With paper-style 100-step episodes and direct, batched calls: about 15 min for the network
  calls (environment overhead not measured).

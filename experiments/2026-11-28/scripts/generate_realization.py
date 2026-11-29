#!/usr/bin/env python3
"""Generate a new mobility realization of the HetNet handover dataset with the ns-3 image.

Runs only the ns-3 part of main.py: one run per (UE, gNB), with the values of the Zenodo
<dataset>/parameters.json and seed = base_seed + UE (main.py:122). Output has the Zenodo layout:

  <out>/parameters.json            Zenodo parameters, "seed" = base_seed (and simTime if overridden)
  <out>/<ue>/<gnb>/traces.csv      ns-3 trace, one row per interval
  <out>/generation_log.csv         one row per finished run: ue, gnb, seed, wall_s, rows

Each run writes to <ue>/<gnb>.partial/ and is renamed to <ue>/<gnb>/ only when it has all rows, so
the script can be stopped and restarted: finished runs are skipped.

The base seed must keep UE seeds disjoint from the Zenodo realization (1234 .. 1234+nUEs-1):
a base of 1235 would give UE 0 the trajectory of Zenodo UE 1.

Usage:
  python generate_realization.py --dataset <zenodo>/dataset --out datasets/hetnet-R1-seed3000 \
      --base-seed 3000 [--n-ues 20] [--jobs 4] [--sim-time 1000] [--image 5g-handover-sim:arm]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BIN = "/app/ns-3-dev/build/scratch/network-simulator/ns3.48-sim-optimized"
SC = "/app/handover-simulator/scenario/sc.txt"
WP = "/app/handover-simulator/waypoints/wp.txt"
N_GNBS = 8
ZENODO_BASE_SEED = 1234


def expected_rows(params: dict) -> int:
    return round(params["simTime"] / params["interval"])


def n_rows(trace: Path) -> int:
    if not trace.is_file():
        return -1
    with trace.open() as f:
        return sum(1 for _ in f) - 1


def run_one(image: str, out: Path, params: dict, base_seed: int, ue: int, gnb: int) -> dict:
    final, partial = out / str(ue) / str(gnb), out / str(ue) / f"{gnb}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    seed = base_seed + ue
    cmd = ["docker", "run", "--rm", "-v", f"{partial}:/out", image, BIN,
           "--path=/out/", f"--logging={int(params['debug'])}", f"--simTime={params['simTime']}", f"--gnb={gnb}",
           f"--sc={SC}", f"--MaxPackets={params['max_packets']}", f"--packetSize={params['packetSize']}",
           f"--bitRate={int(params['bitRate'])}", f"--seed={seed}", f"--int={int(params['interval'] * 1e6)}",
           f"--errorModel={params['errorModel']}", f"--tolerance={params['tolerance']}",
           f"--speed={params['speed']}", f"--trayectoryTime={params['trayectoryTime']}", f"--wp={WP}"]
    t0 = time.time()
    with (partial / "ns3.log").open("w") as log:
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log).returncode
    wall = time.time() - t0
    rows = n_rows(partial / "traces.csv")
    if rc != 0 or rows != expected_rows(params):
        raise RuntimeError(f"UE {ue} gNB {gnb}: rc={rc}, rows={rows} (expected {expected_rows(params)}); "
                           f"see {partial / 'ns3.log'}")
    (partial / "ns3.log").unlink()
    partial.rename(final)
    return {"ue": ue, "gnb": gnb, "seed": seed, "wall_s": round(wall, 1), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="Zenodo dataset folder (read for parameters.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-seed", type=int, required=True)
    ap.add_argument("--n-ues", type=int, default=None, help="Default: nUEs of parameters.json (20)")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel runs (about 1.6 GB of Docker memory each)")
    ap.add_argument("--sim-time", type=float, default=None, help="Override simTime (s); for tests only")
    ap.add_argument("--image", default="5g-handover-sim:arm")
    args = ap.parse_args()

    dataset, out = args.dataset.resolve(), args.out.resolve()
    if out == dataset or dataset in out.parents or out in dataset.parents:
        sys.exit("--out must be outside the Zenodo dataset folder (read-only)")
    params = json.loads((dataset / "parameters.json").read_text())
    n_ues = args.n_ues or params["nUEs"]
    if abs(args.base_seed - ZENODO_BASE_SEED) < max(n_ues, params["nUEs"]):
        sys.exit(f"--base-seed {args.base_seed}: UE seeds would overlap the Zenodo seeds "
                 f"{ZENODO_BASE_SEED}..{ZENODO_BASE_SEED + params['nUEs'] - 1}")
    params = {**params, "seed": args.base_seed, "nUEs": n_ues}
    if args.sim_time is not None:
        params["simTime"] = args.sim_time

    out.mkdir(parents=True, exist_ok=True)
    pj = out / "parameters.json"
    if pj.is_file() and json.loads(pj.read_text()) != params:
        sys.exit(f"{pj} exists with other parameters; use a new --out")
    pj.write_text(json.dumps(params, indent=4) + "\n")

    todo = [(ue, g) for ue in range(n_ues) for g in range(N_GNBS)
            if n_rows(out / str(ue) / str(g) / "traces.csv") != expected_rows(params)]
    print(f"{n_ues} UEs x {N_GNBS} gNBs, base seed {args.base_seed}: {n_ues * N_GNBS - len(todo)} done, "
          f"{len(todo)} to run with {args.jobs} jobs", flush=True)
    log_path = out / "generation_log.csv"
    new_log = not log_path.is_file()
    failed = 0
    with log_path.open("a", newline="") as lf, ThreadPoolExecutor(args.jobs) as pool:
        writer = csv.DictWriter(lf, fieldnames=["ue", "gnb", "seed", "wall_s", "rows"])
        if new_log:
            writer.writeheader()
        futures = {pool.submit(run_one, args.image, out, params, args.base_seed, ue, g): (ue, g) for ue, g in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
                writer.writerow(row)
                lf.flush()
                print(f"[{k}/{len(todo)}] UE {row['ue']} gNB {row['gnb']}: {row['wall_s']:.0f} s", flush=True)
            except RuntimeError as e:
                failed += 1
                print(f"[{k}/{len(todo)}] FAILED {e}", flush=True)
    print(f"finished: {len(todo) - failed} runs, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

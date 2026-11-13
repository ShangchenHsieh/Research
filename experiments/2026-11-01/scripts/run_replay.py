#!/usr/bin/env python3
"""Run the repo's own handover replay (main.py --trace) on the Zenodo traces, without DDQN.

What it does:
1. Makes a staging folder <out>/nUE-XX/ that holds symlinks 0..N-1 -> <dataset>/<ue>
   and a parameters.json (the Zenodo dataset ships without one, but main.py needs it).
2. Puts stub modules for `tensorflow` and `simulator_gti_dqn` in sys.modules, so main.py
   runs A3, CHO, SBGH and ideal-SBGH and skips DDQN (no trained weights are published).
3. Runs the unmodified main.py as __main__ with `--trace <staging folder>`.

main.py writes only to <staging folder>/results/<ALGO>/, so the dataset stays read-only.

Usage:
  python run_replay.py --src <repo>/handover-simulator/src --dataset <zenodo>/dataset \
      --out <outdir> --n-ues 20 [--sim-time 1000]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import runpy
import sys
import time
import types
from pathlib import Path

# Values from the dataset README provenance table and main.py defaults.
# In --trace mode main.py reads these from parameters.json and ignores the CLI.
BASE_PARAMETERS: dict[str, object] = {
    "debug": 0,
    "simTime": 1000.0,
    "max_packets": 0,
    "seed": 1234,
    "nUEs": None,  # set per run
    "interval": 0.1,
    "errorModel": "ns3::NrEesmCcT1",
    "tolerance": 1.0,
    "Hys": 5.0,
    "NrMeasureInt": 0.1,
    "A3Offset": 3.0,
    "packetSize": 1000,
    "bitRate": 380000000,
    "timeToTrigger": 0.1,
    "speed": 10.0,
    "trayectoryTime": 5.0,
}


def stage_run(dataset: Path, run_dir: Path, n_ues: int, sim_time: float | None) -> None:
    """Create the trace folder layout main.py expects, with symlinks to the dataset."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for ue in range(n_ues):
        src = (dataset / str(ue)).resolve()
        if not src.is_dir():
            raise FileNotFoundError(src)
        link = run_dir / str(ue)
        if link.is_symlink() or link.exists():
            if link.resolve() != src:
                raise RuntimeError(f"{link} exists and does not point to {src}")
            continue
        link.symlink_to(src, target_is_directory=True)
    params = dict(load_base_parameters(dataset), nUEs=n_ues)
    if sim_time is not None:
        params["simTime"] = sim_time
    (run_dir / "parameters.json").write_text(json.dumps(params, indent=4))


def load_base_parameters(dataset: Path) -> dict[str, object]:
    """Use <dataset>/parameters.json (from make_parameters_json.py) if present, else the built-in values."""
    f = dataset / "parameters.json"
    if not f.is_file():
        return dict(BASE_PARAMETERS)
    params = json.loads(f.read_text())
    missing = set(BASE_PARAMETERS) - set(params)
    if missing:
        raise ValueError(f"{f} lacks keys {sorted(missing)}")
    return params


def install_stubs() -> None:
    """Replace TensorFlow and the DDQN simulator with no-op modules."""
    tf_stub = types.ModuleType("tensorflow")
    sys.modules["tensorflow"] = tf_stub

    ddqn_stub = types.ModuleType("simulator_gti_dqn")

    def simulate_gti_dqn_handover(*_args, **_kwargs) -> None:
        print("[run_replay] DDQN skipped (no published trained weights).", flush=True)

    ddqn_stub.simulate_gti_dqn_handover = simulate_gti_dqn_handover  # type: ignore[attr-defined]
    sys.modules["simulator_gti_dqn"] = ddqn_stub


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="<repo>/handover-simulator/src")
    ap.add_argument("--dataset", type=Path, required=True, help="Zenodo dataset folder with <ue>/<gnb>/traces.csv")
    ap.add_argument("--out", type=Path, required=True, help="Output root; run goes to <out>/nUE-XX")
    ap.add_argument("--n-ues", type=int, required=True)
    ap.add_argument("--sim-time", type=float, default=None, help="Default: simTime from <dataset>/parameters.json (1000)")
    args = ap.parse_args()

    src = args.src.resolve()
    run_dir = (args.out / f"nUE-{args.n_ues:02d}").resolve()
    stage_run(args.dataset, run_dir, args.n_ues, args.sim_time)

    install_stubs()
    # macOS defaults to "spawn": each A3 worker would re-import main.py without the stubs
    # (and fail on `import keras`), so the pool hangs. "fork" makes workers inherit the stubs.
    multiprocessing.set_start_method("fork", force=True)
    sys.path.insert(0, str(src))
    os.chdir(src)  # main.py loads logging.conf from the working directory
    sys.argv = ["main.py", "--trace", str(run_dir)]

    t0 = time.time()
    runpy.run_path(str(src / "main.py"), run_name="__main__")
    elapsed = time.time() - t0
    (run_dir / "wall_time_s.txt").write_text(f"{elapsed:.1f}\n")
    print(f"[run_replay] nUEs={args.n_ues} finished in {elapsed:.1f} s -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()

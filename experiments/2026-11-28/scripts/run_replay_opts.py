#!/usr/bin/env python3
"""experiments/2026-11-01/scripts/run_replay.py with extra main.py flags (e.g. --hoCost interruption).

Same staging and stubs (A3, CHO, SBGH, ideal-SBGH; DDQN stubbed). Everything after `--` goes to main.py.

Usage:
  python run_replay_opts.py --src <repo>/handover-simulator/src --dataset <zenodo>/dataset \
      --out <outdir> --n-ues 2 -- --hoCost interruption --hoInterruption 0.02
"""
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import os
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("run_replay", ROOT / "experiments/2026-11-01/scripts/run_replay.py")
run_replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_replay)


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-ues", type=int, required=True)
    args = ap.parse_args(own)

    src = args.src.resolve()
    run_dir = (args.out / f"nUE-{args.n_ues:02d}").resolve()
    run_replay.stage_run(args.dataset, run_dir, args.n_ues, None)
    run_replay.install_stubs()
    multiprocessing.set_start_method("fork", force=True)
    sys.path.insert(0, str(src))
    os.chdir(src)
    sys.argv = ["main.py", "--trace", str(run_dir), *extra]
    t0 = time.time()
    runpy.run_path(str(src / "main.py"), run_name="__main__")
    print(f"[run_replay_opts] nUEs={args.n_ues} extra={extra} finished in {time.time() - t0:.1f} s -> {run_dir}", flush=True)


if __name__ == "__main__":
    main()

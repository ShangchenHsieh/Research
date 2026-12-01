#!/usr/bin/env python3
"""Run train_ddqn.py (paper schedule) for several UE counts and record wall time per phase.

Each run is a full train + online evaluation, as in Rua-Estevez et al. (OJCOMS 2026, Sec. V-A):
900 episodes x 100 thinned intervals, then online evaluation on the full 10,000-interval trace.
Phases come from output-file mtimes, so the simulator code is not changed:
  train = start -> last train_results/agent_*.weights.h5
  eval  = train end -> last train_results/after_eval/agent_*.weights.h5
  post  = eval end -> scenario-score.txt (gNB replay, restricted UE replay, metrics)

Usage:
  time_ddqn_runs.py --src <worktree>/5g-handover-sim/handover-simulator/src --python <venv-tf>/bin/python \
                    --trace <zenodo>/dataset --out <dir> --n-ues 10 20 5 1 [--seed 0]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path


def last_mtime(folder: Path, pattern: str) -> float:
    files = list(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {pattern} in {folder}")
    return max(f.stat().st_mtime for f in files)


def git_commit(path: Path) -> str:
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def run_one(args: argparse.Namespace, n_ues: int) -> dict:
    out = args.out / f"nUE-{n_ues:02d}-seed{args.seed}"
    if (out / "timing.json").exists():
        print(f"skip {out} (timing.json exists)", flush=True)
        return json.loads((out / "timing.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(args.python), str(args.src / "train_ddqn.py"), "--trace", str(args.trace), "--out", str(out),
           "--n-ues", str(n_ues), "--episodes", str(args.episodes), "--train-stride", str(args.train_stride),
           "--seed", str(args.seed)]
    print(f"[{time.strftime('%H:%M:%S')}] start N={n_ues}: {' '.join(cmd)}", flush=True)
    commit = git_commit(args.src)  # before the run: the branch can move while it runs
    t0 = time.time()
    with open(out / "stderr.log", "w") as err:
        subprocess.run(cmd, cwd=args.src, stderr=err, check=True)
    t_end = time.time()
    res = out / "results" / "DDQN"
    t_train = last_mtime(res / "train_results", "agent_*.weights.h5")
    t_eval = last_mtime(res / "train_results" / "after_eval", "agent_*.weights.h5")
    t_score = (res / "scenario-score.txt").stat().st_mtime
    timing = {
        "n_ues": n_ues, "seed": args.seed, "episodes": args.episodes, "train_stride": args.train_stride,
        "train_s": round(t_train - t0, 1), "eval_s": round(t_eval - t_train, 1),
        "post_s": round(t_score - t_eval, 1), "total_s": round(t_end - t0, 1),
        "code_commit": commit, "machine": platform.machine(), "platform": platform.platform(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)),
    }
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] done N={n_ues}: {timing}", flush=True)
    return timing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="handover-simulator/src with train_ddqn.py")
    ap.add_argument("--python", type=Path, required=True, help="Python with TensorFlow (.venv-tf)")
    ap.add_argument("--trace", type=Path, required=True, help="Zenodo dataset folder (read-only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-ues", type=int, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=900)
    ap.add_argument("--train-stride", type=int, default=100)
    args = ap.parse_args()
    args.src, args.out, args.trace = args.src.resolve(), args.out.resolve(), args.trace.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [run_one(args, n) for n in args.n_ues]
    with open(args.out / f"timing-seed{args.seed}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

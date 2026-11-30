#!/usr/bin/env python3
"""Run experiments/2026-11-28/scripts/run_replay_opts.py (A3, CHO, SBGH, ideal-SBGH) with a pool size
that matches the Slurm allocation.

The simulator sizes its process pools with multiprocessing.cpu_count() (main.py:333,
simulator_3gpp.py:220, simulator_3gpp_rel16.py:366). On a cluster node that is every core of the node,
not the cores of the job, so the pool would oversubscribe the allocation. This wrapper replaces
cpu_count() with the number of CPUs the job may use, then runs the replay unchanged. The pool size does
not change the results (each UE is simulated independently).

Usage: python hpc_replay.py <run_replay_opts.py arguments>
"""
from __future__ import annotations

import multiprocessing
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def allocated_cpus() -> int:
    if "SLURM_CPUS_PER_TASK" in os.environ:
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    return len(os.sched_getaffinity(0))


def main() -> None:
    n = allocated_cpus()
    multiprocessing.cpu_count = lambda: n  # type: ignore[assignment]
    target = ROOT / "experiments/2026-11-28/scripts/run_replay_opts.py"
    sys.argv = [str(target), *sys.argv[1:]]
    print(f"[hpc_replay] pool size {n}", flush=True)
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()

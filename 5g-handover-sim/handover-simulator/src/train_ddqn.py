#!/usr/bin/env python3
"""Train and evaluate only the multi-agent DDQN on existing traces (no ns-3, no baselines).

Reads <trace>/parameters.json and <trace>/<ue>/<gnb>/traces.csv as `main.py --trace` does, then
calls simulate_gti_dqn_handover() with the chosen training schedule. Results go to
<out>/results/DDQN/ (same layout as main.py), never into the trace folder. The simulator's
per-step printout goes to <out>/train_ddqn.log; <out>/ddqn_run.json records the run.

Schedules:
  paper (Rua-Estevez et al., OJCOMS 2026, Sec. V-A): --train-stride 100 --episodes 900
  released main.py:                                  --train-stride 1   --episodes 900

Saved model: <out>/results/DDQN/train_results/ after training, and train_results/after_eval/
after online evaluation. --load <folder> skips training and evaluates the agents saved there
(e.g. train on a cluster, evaluate later).

Options added on 2026-11-28 (defaults = paper protocol / released code):
  --ho-cost interruption --ho-interruption 0.02   handover cost that lowers throughput and the reward
  --min-stay N                                    minimum N intervals on a gNB between handovers
  --train-trace <folder>                          train on another mobility realization (held-out test)
<out>/results/handover-metrics.csv gives the handover rate, ping-pong rate and dwell time.

Usage:
  python train_ddqn.py --trace <zenodo>/dataset --out <dir> [--n-ues 10] [--episodes 900]
                       [--train-stride 100] [--frozen-eval] [--seed 0]
  python train_ddqn.py --trace <zenodo>/dataset --out <dir> --load <run>/results/DDQN/train_results \
                       [--n-ues 10] [--frozen-eval] [--seed 0]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

HERE = Path(__file__).resolve().parent
HO_INTERVAL = 0.1  # main.py's default HOInterval: penalty time of the released latency cost


def add_interval_columns(sim_dataframes, interval: float) -> None:
    """Add the *Diff and Throughput columns in place, exactly as main.py does."""
    for ue_dfs in sim_dataframes:
        for df in ue_dfs:
            for c in ("TxPackets", "TxBytes", "RxPackets", "RxBytes", "LostPackets"):
                df[c + "Diff"] = df[c].diff()
                df.loc[0, c + "Diff"] = df.loc[0, c]
            df["Throughput"] = (df["RxBytesDiff"] * 8) / interval


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=Path, required=True, help="Folder with parameters.json and <ue>/<gnb>/traces.csv")
    ap.add_argument("--out", type=Path, required=True, help="Output folder; results go to <out>/results/DDQN")
    ap.add_argument("--n-ues", type=int, default=None, help="Use UEs 0..N-1 (default: nUEs in parameters.json)")
    ap.add_argument("--episodes", type=int, default=900)
    ap.add_argument("--train-stride", type=int, default=100, help="100 = paper's 100-fold sample; 1 = released full trace")
    ap.add_argument("--frozen-eval", action="store_true", help="Evaluate a frozen greedy policy (default: online learning)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load", type=Path, default=None,
                    help="Folder with saved agents (agent_model_<ue>.weights.h5, ...); skips training")
    ap.add_argument("--sc", type=Path, default=HERE / "../scenario/sc.txt", help="Scenario file")
    ap.add_argument("--ho-cost", choices=("latency", "interruption"), default="latency",
                    help="latency (released): +20 ms latency; interruption: no data for --ho-interruption s")
    ap.add_argument("--ho-interruption", type=float, default=0.020, help="Interruption time (s), --ho-cost interruption")
    ap.add_argument("--min-stay", type=int, default=0, help="Minimum intervals on a gNB between handovers (0 = released)")
    ap.add_argument("--train-trace", type=Path, default=None,
                    help="Folder (same layout as --trace) of another mobility realization to train on")
    args = ap.parse_args()

    trace, out = args.trace.resolve(), args.out.resolve()
    if out == trace or trace in out.parents:
        sys.exit(f"--out must not be inside --trace ({trace}); the trace folder is read-only")
    load_dir = args.load.resolve() if args.load else None
    if load_dir is not None and not load_dir.is_dir():
        sys.exit(f"--load folder not found: {load_dir}")
    params = json.loads((trace / "parameters.json").read_text())
    n_ues = args.n_ues or params["nUEs"]
    if not 1 <= n_ues <= params["nUEs"]:
        sys.exit(f"--n-ues must be in 1..{params['nUEs']}")

    sys.path.insert(0, str(HERE))
    import keras
    import tensorflow as tf
    from handover_metrics import write_handover_metrics
    from simulator_gti_dqn import simulate_gti_dqn_handover
    from utils import handover_penalty, load_dataframes, parse_scenario_file

    keras.utils.set_random_seed(args.seed)  # Python, NumPy and TensorFlow
    tf.config.experimental.enable_op_determinism()
    scenario = parse_scenario_file(str(args.sc.resolve()))
    n_gnbs = len(scenario["gnbs"])
    dfs = load_dataframes(str(trace), n_ues, n_gnbs)
    add_interval_columns(dfs, params["interval"])
    intervals = dfs[0][0]["Time"].unique()
    train_dfs = None
    if args.train_trace is not None:
        train_trace = args.train_trace.resolve()
        if train_trace == trace:
            sys.exit("--train-trace must differ from --trace")
        train_dfs = load_dataframes(str(train_trace), n_ues, n_gnbs)
        add_interval_columns(train_dfs, params["interval"])
    penalty, penalty_time = handover_penalty(args.ho_cost, args.ho_interruption, HO_INTERVAL)

    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_ddqn.log"
    training = f"loaded from {load_dir}" if load_dir else f"{args.episodes} episodes, train stride {args.train_stride}"
    print(f"DDQN: {n_ues} UEs, {training}, {'frozen' if args.frozen_eval else 'online'} evaluation, "
          f"seed {args.seed}; log: {log_path}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as log, contextlib.redirect_stdout(log):
        simulate_gti_dqn_handover(n_ues, params["debug"], str(out), n_gnbs, params["interval"], dfs, intervals,
                                  scenario, params["packetSize"], penalty, penalty_time,
                                  episodes=args.episodes, train_stride=args.train_stride,
                                  online_eval=not args.frozen_eval,
                                  load_dir=str(load_dir) if load_dir else None,
                                  min_stay=args.min_stay, train_dataframes=train_dfs)
    metrics = write_handover_metrics(out / "results", params["interval"])
    wall = time.time() - t0
    run = {
        "args": {k: str(v) for k, v in vars(args).items()}, "n_ues": n_ues, "trained": load_dir is None,
        "trace_parameters": params,
        "penalty": penalty, "penalty_time": penalty_time, "wall_time_s": round(wall, 1),
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__},
    }
    (out / "ddqn_run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"DDQN finished in {wall:.1f} s -> {out / 'results' / 'DDQN'}; handover metrics: {metrics}", flush=True)


if __name__ == "__main__":
    main()

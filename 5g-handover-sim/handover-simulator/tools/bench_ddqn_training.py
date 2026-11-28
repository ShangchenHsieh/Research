#!/usr/bin/env python3
"""Time a small slice of the DDQN training loop and extrapolate the time of one full training run.

The loop body is copied from simulator_gti_dqn.py (ed7d43c, lines 52-90). Only timers are added.
Run it against the released code and against a modified copy, with the same arguments, to
measure a speed-up. Prints from Environment.step() and DQNAgent.replay() go to a log file.

Usage:
  python bench_ddqn_training.py --src <repo>/handover-simulator/src --dataset <zenodo>/dataset \
      --n-ues 10 --episodes 2 --steps 300 --json before.json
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

ENV_PARTS = ("observe", "set_action", "step", "reward", "remember")
INTERVAL_S = 0.1
PACKET_SIZE = 1000
PENALTY = {"Latency": 0.020}
# Released agent schedule (dqn.py before 2026-11-28): epsilon starts at 0.9, x0.995 per replay while > 0.01.
# dqn.py now decays epsilon once per episode (end_episode); this timing model keeps the released schedule.
EPS0, EPS_MIN, EPS_DECAY = 0.9, 0.01, 0.995
REPLAY_EVERY, REPLAY_BATCH = 100, 100


def load_traces(dataset: Path, n_ues: int, n_gnbs: int):
    """Load traces and add the *Diff and Throughput columns exactly as main.py does."""
    import pandas as pd

    dfs = []
    for ue in range(n_ues):
        row = []
        for g in range(n_gnbs):
            df = pd.read_csv(dataset / str(ue) / str(g) / "traces.csv")
            for c in ("TxPackets", "TxBytes", "RxPackets", "RxBytes", "LostPackets"):
                df[c + "Diff"] = df[c].diff()
                df.loc[0, c + "Diff"] = df.loc[0, c]
            df["Throughput"] = (df["RxBytesDiff"] * 8) / INTERVAL_S
            row.append(df)
        dfs.append(row)
    return dfs


def run_slice(Environment, DQNAgent, dfs, intervals, scenario, n_ues: int, n_gnbs: int,
              episodes: int, epsilon: float | None) -> dict:
    """Released training loop (simulator_gti_dqn.py:52-90) with timers."""
    pc = time.perf_counter
    tm = dict.fromkeys(ENV_PARTS + ("act", "replay"), 0.0)
    n_replay = 0
    env = Environment(dfs, intervals, scenario, n_ues, INTERVAL_S, PACKET_SIZE,
                      penalty_dict=PENALTY, penalty_time=0.1)
    agents = [DQNAgent(n_gnbs, env.get_observation(0).shape[0]) for _ in range(n_ues)]
    if epsilon is not None:
        for a in agents:
            a.epsilon = epsilon
    seen_obs = []
    t_start = pc()
    for _e in range(episodes):
        env.reset()
        for i, _ in enumerate(intervals):
            observations, actions, next_observations = [], [], []
            for ue_id in range(n_ues):
                t0 = pc(); observation = env.get_observation(ue_id); t1 = pc()
                action = agents[ue_id].act(observation); t2 = pc()
                env.set_action(ue_id, action); t3 = pc()
                tm["observe"] += t1 - t0; tm["act"] += t2 - t1; tm["set_action"] += t3 - t2
                observations.append(observation); actions.append(action)
            t0 = pc(); env.step(); tm["step"] += pc() - t0
            for ue_id in range(n_ues):
                t0 = pc(); next_observation = env.get_observation(ue_id); t1 = pc()
                reward = env.get_reward(ue_id); t2 = pc()
                tm["observe"] += t1 - t0; tm["reward"] += t2 - t1
                next_observations.append(next_observation)
                t0 = pc()
                agents[ue_id].remember(observations[ue_id], actions[ue_id], reward, next_observations[ue_id], False)
                tm["remember"] += pc() - t0
                if i % REPLAY_EVERY == 0 and len(agents[ue_id].memory) > REPLAY_BATCH:
                    t0 = pc(); agents[ue_id].replay(REPLAY_BATCH); tm["replay"] += pc() - t0
                    n_replay += 1
                if env.is_done():
                    env.reset()
                    break
            seen_obs.append(observations[0])
    wall = pc() - t_start
    steps = episodes * len(intervals)
    return {"wall_s": wall, "steps": steps, "n_replay": n_replay, "parts_s": tm,
            "env_step_s": sum(tm[k] for k in ENV_PARTS) / steps, "agent": agents[0], "obs": seen_obs}


def micro(agent, observations: list, n_act: int = 200, n_replay: int = 5) -> dict:
    """Per-call cost of act() when it uses the network, when it explores, and of replay(100)."""
    pc = time.perf_counter
    saved = agent.epsilon
    obs = [observations[k % len(observations)] for k in range(n_act)]
    agent.epsilon = 0.0; agent.act(obs[0])  # warm-up
    t0 = pc()
    for o in obs:
        agent.act(o)
    act_net = (pc() - t0) / n_act
    agent.epsilon = 1.0
    t0 = pc()
    for o in obs:
        agent.act(o)
    act_rand = (pc() - t0) / n_act
    agent.epsilon = saved
    t0 = pc()
    for _ in range(n_replay):
        agent.replay(REPLAY_BATCH)
    replay = (pc() - t0) / n_replay
    return {"act_net_s": act_net, "act_rand_s": act_rand, "replay_s": replay}


def extrapolate(env_step_s: float, act_net_s: float, act_rand_s: float, replay_s: float,
                n_ues: int, episodes: int, steps: int) -> dict[str, float]:
    """Seconds for one training run, walking the released epsilon and replay schedule."""
    eps, mem, n_rep, act = EPS0, 0, 0, 0.0
    for _e in range(episodes):
        for i in range(0, steps, REPLAY_EVERY):
            seg = min(REPLAY_EVERY, steps - i)
            # Step i: act with current eps, store one sample, maybe replay (decays eps for later steps).
            act += (1 - eps) * act_net_s + eps * act_rand_s
            mem = min(mem + 1, 500)
            if mem > REPLAY_BATCH:
                n_rep += 1
                if eps > EPS_MIN:
                    eps *= EPS_DECAY
            act += (seg - 1) * ((1 - eps) * act_net_s + eps * act_rand_s)
            mem = min(mem + seg - 1, 500)
    total_steps = episodes * steps
    out = {"env": total_steps * env_step_s, "act": n_ues * act, "replay": n_ues * n_rep * replay_s}
    out["total"] = sum(out.values())
    out["network_share"] = (out["act"] + out["replay"]) / out["total"]
    out["replays_per_agent"] = n_rep
    out["final_epsilon"] = eps
    return out


def human(seconds: float) -> str:
    if seconds >= 2 * 86400:
        return f"{seconds / 86400:.1f} days"
    if seconds >= 2 * 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 60:.1f} min"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--n-ues", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--epsilon", type=float, default=None, help="Override the agent's starting epsilon")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    src = args.src.resolve()
    sys.path.insert(0, str(src))
    import keras
    import tensorflow as tf
    from dqn import DQNAgent
    from environment import Environment
    from utils import parse_scenario_file

    keras.utils.set_random_seed(args.seed)
    scenario = parse_scenario_file(str(src / "../scenario/sc.txt"))
    n_gnbs = len(scenario["gnbs"])
    dfs = load_traces(args.dataset.resolve(), args.n_ues, n_gnbs)
    intervals = dfs[0][0]["Time"].unique()[: args.steps]

    args.json.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.json.with_suffix(".log")
    with open(log_path, "w") as log, contextlib.redirect_stdout(log):
        r = run_slice(Environment, DQNAgent, dfs, intervals, scenario, args.n_ues, n_gnbs,
                      args.episodes, args.epsilon)
        m = micro(r["agent"], r["obs"])
    replay_s = r["parts_s"]["replay"] / r["n_replay"] if r["n_replay"] else m["replay_s"]

    schedules = {"released_900x10000": (900, 10_000), "paper_900x100": (900, 100)}
    ext = {k: extrapolate(r["env_step_s"], m["act_net_s"], m["act_rand_s"], replay_s, args.n_ues, e, s)
           for k, (e, s) in schedules.items()}
    result = {
        "src": str(src), "args": {k: str(v) for k, v in vars(args).items()},
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__},
        "slice": {k: r[k] for k in ("wall_s", "steps", "n_replay", "parts_s", "env_step_s")},
        "micro": m, "replay_s_used": replay_s, "extrapolation_s": ext,
    }
    args.json.write_text(json.dumps(result, indent=2))

    print(f"slice: {r['steps']} steps x {args.n_ues} UEs in {r['wall_s']:.1f} s, {r['n_replay']} replays")
    print("  parts (s): " + ", ".join(f"{k} {v:.2f}" for k, v in r["parts_s"].items()))
    print(f"  env per step (all UEs): {r['env_step_s'] * 1e3:.2f} ms")
    print(f"micro: act(network) {m['act_net_s'] * 1e3:.2f} ms, act(random) {m['act_rand_s'] * 1e3:.3f} ms, "
          f"replay(100) {replay_s * 1e3:.0f} ms")
    for k, x in ext.items():
        print(f"{k:>20s}: total {human(x['total'])} (env {human(x['env'])}, act {human(x['act'])}, "
              f"replay {human(x['replay'])}); network share {100 * x['network_share']:.1f} %")


if __name__ == "__main__":
    main()

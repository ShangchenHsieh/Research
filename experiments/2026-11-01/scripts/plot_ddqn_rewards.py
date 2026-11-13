#!/usr/bin/env python3
"""Plot the DDQN offline-training reward curve and compare it with the paper's Fig. 6.

Reference values are from the paper's text (Rua-Estevez et al., OJCOMS 2026, Sec. V-A): the average
reward rises "from 0.28 to 0.32" over the first 100 episodes and reaches "approximately 0.35 by
episode 900"; Fig. 6 also shows a moving average over 10 episodes.

Input: <run>/results/DDQN/rewards.csv (one row per episode, written by simulate_gti_dqn_handover).
Output: <out>.png and printed numbers.

Usage: python plot_ddqn_rewards.py --rewards <run>/results/DDQN/rewards.csv --out <png>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_POINTS = [(1, 0.28), (100, 0.32), (900, 0.35)]  # (episode, reward), from the paper's text
WINDOW = 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rewards", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    r = pd.read_csv(args.rewards).iloc[:, 0].to_numpy(dtype=float)
    ep = np.arange(1, len(r) + 1)
    ma = pd.Series(r).rolling(WINDOW, min_periods=WINDOW).mean().to_numpy()

    print(f"episodes: {len(r)}")
    print(f"mean reward, episodes 1-10:   {r[:10].mean():.3f}   (paper: 0.28 at the start)")
    if len(r) >= 100:
        print(f"10-ep moving avg at ep 100:   {ma[99]:.3f}   (paper: 0.32)")
    print(f"mean reward, last 10 episodes: {r[-10:].mean():.3f}   (paper: about 0.35 at ep 900)")
    print(f"min / max episode reward:      {r.min():.3f} / {r.max():.3f}")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
    fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
    ax.plot(ep, r, color="#86b6ef", lw=1, label="per episode")
    ax.plot(ep, ma, color="#2a78d6", lw=2, label=f"{WINDOW}-episode moving average")
    px, py = zip(*PAPER_POINTS)
    ax.plot(px, py, ls="none", marker="o", ms=8, mfc="white", mec="#333", mew=1.5, label="paper, Fig. 6 (values in text)")
    for x, y in PAPER_POINTS:
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(6, 6), color="#333", fontsize=8)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average reward")
    ax.set_title("DDQN offline training reward: this run vs paper", loc="left", fontsize=10, color="#222")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="best")
    fig.savefig(args.out, dpi=150)
    print(f"plot: {args.out}")


if __name__ == "__main__":
    main()

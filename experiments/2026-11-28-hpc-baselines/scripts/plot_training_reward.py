"""DDQN training reward per episode, both handover costs, for a few UE counts.

Reads <outputs>/runs/ddqn/<cost>/nUE-XX/seed-<seed>/train/results/DDQN/rewards.csv (one mean reward per
training episode, written by simulator_gti_dqn.py) and draws one panel per handover cost, with the
exploration rate epsilon in a separate panel below (same x axis, no second y axis).

Reward [code, environment.py get_reward]: UE throughput / 385 Mbit/s, scaled down when the gNB is overloaded.
Epsilon [code, dqn.py]: 0.9 x 0.995 per episode, floor 0.01 (reached at about episode 900).

Usage:
    python plot_training_reward.py --outputs <run outputs dir> --out ddqn_reward_seed0.png [--seed 0] [--n-ues 1 5 10 20]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COSTS = {"latency": "Handover cost: +20 ms latency (paper)", "interruption": "Handover cost: 20 ms interruption"}
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e", "#0f4a96"]  # ordinal blue (validated light-surface ramp)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
EPS0, EPS_DECAY, EPS_MIN = 0.9, 0.995, 0.01


def load_rewards(outputs: Path, cost: str, n: int, seed: int) -> np.ndarray:
    path = outputs / "runs/ddqn" / cost / f"nUE-{n:02d}" / f"seed-{seed}" / "train/results/DDQN/rewards.csv"
    return np.loadtxt(path, skiprows=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outputs", type=Path, required=True, help="run outputs dir (contains runs/ddqn/...)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ues", type=int, nargs="+", default=[1, 5, 10, 20])
    ap.add_argument("--window", type=int, default=20, help="moving-average window (episodes)")
    a = ap.parse_args()
    if len(a.n_ues) > len(RAMP):
        ap.error(f"at most {len(RAMP)} UE counts")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08, "wspace": 0.12})
    w = a.window
    n_ep = 0
    for j, (cost, title) in enumerate(COSTS.items()):
        r_ax, e_ax = ax[0, j], ax[1, j]
        for n, color in zip(a.n_ues, RAMP):
            y = load_rewards(a.outputs, cost, n, a.seed)
            ep = np.arange(len(y))
            n_ep = max(n_ep, len(y))
            r_ax.plot(ep, y, color=color, lw=0.6, alpha=0.25)
            r_ax.plot(ep[w - 1:], np.convolve(y, np.ones(w) / w, mode="valid"), color=color, lw=2,
                      label=f"{n} UE" + ("s" if n > 1 else ""))
        r_ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        r_ax.set_ylim(0.35, 1.02)
        ep = np.arange(n_ep)
        e_ax.plot(ep, np.maximum(EPS0 * EPS_DECAY ** ep, EPS_MIN), color=INK2, lw=1.5)
        e_ax.set_ylim(0, 1)
        e_ax.set_xlabel("Training episode")
        e_ax.set_xlim(0, n_ep)
        for x in (r_ax, e_ax):
            x.grid(True, color=GRID, lw=0.6)
            x.spines[["top", "right"]].set_visible(False)
        if j == 0:
            r_ax.set_ylabel("Mean reward per step")
            e_ax.set_ylabel("ε (random\nactions)")
        else:
            r_ax.tick_params(labelleft=False)
            e_ax.tick_params(labelleft=False)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, ncol=len(h), loc="upper center", frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, -0.02,
             f"DDQN, seed {a.seed}, paper schedule ({n_ep} episodes on the 100-fold thinned Zenodo trace). Thick line: "
             f"{w}-episode moving average; thin line: per episode.\nReward = UE throughput / 385 Mbit/s, reduced when "
             f"the gNB is overloaded. ε decays {EPS0} × {EPS_DECAY} per episode and reaches {EPS_MIN} only at episode ~900.",
             fontsize=7, color=INK2, va="top")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, bbox_inches="tight", facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

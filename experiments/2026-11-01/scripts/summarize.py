#!/usr/bin/env python3
"""Summarize a replay sweep into the paper's metrics (Figs. 7-9) plus handover metrics.

Input: <sweep>/nUE-XX/results/<ALGO>/ue-restricted/UE-*.csv, as written by main.py.
Output: <out>/summary.csv (table view) and <out>/metrics_vs_nues.png.

Metric definitions are ours; the paper names the metrics but gives no formulas:
  agg_thr_mbps    mean over intervals of sum over UEs of restricted Throughput
  loss_total_pct  100 * sum LostPackets / sum (RxPacketsDiff + LostPackets); channel (ns-3) + saturation loss
  loss_sat_pct    100 * sum (restricted - ideal LostPackets) / sum ideal RxPacketsDiff; saturation only,
                  which is the paper's Fig. 8 definition ("cannot be transmitted due to the saturation")
  latency_ms      packet-weighted mean Latency: sum Latency*RxPacketsDiff / sum RxPacketsDiff
  ho_per_ue       mean over UEs of the number of serving-cell changes (first attach not counted)
  pingpong_pct    100 * (HOs that return to the previous cell within PINGPONG_S) / all HOs
  worst_ue_mbps   min over UEs of the UE's time-mean restricted throughput
  scen_thr_mbps   cross-check: mean over intervals of scenario.csv Throughput (gNB-side sum)

Usage: python summarize.py --sweep <outputs/sweep> --out <outputs/summary>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PINGPONG_S = 1.0
ALGOS: list[tuple[str, str]] = [  # (results folder, label), fixed order = fixed color
    ("3GPP_A3", "A3 (Rel-15)"),
    ("3GPP_REL16_CHO", "CHO (Rel-16)"),
    ("SBGH", "SBGH"),
    ("ideal-SBGH", "ideal-SBGH"),
    ("DDQN", "DDQN"),
]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical slots 1-5
MARKERS = ["o", "s", "^", "D", "v"]


def handover_stats(cells: pd.Series, times: pd.Series) -> tuple[int, int]:
    """Count serving-cell changes and ping-pongs (A->B then B->A within PINGPONG_S)."""
    s = pd.DataFrame({"t": times.to_numpy(), "c": cells.to_numpy()}).dropna()
    if s.empty:
        return 0, 0
    change = s["c"].ne(s["c"].shift())
    change.iloc[0] = False  # first attach is not a handover
    prev_cells = s["c"].shift()[change]
    hos = s[change]
    rows = list(zip(hos["t"], prev_cells, hos["c"]))
    n_pp = sum(
        1
        for (t0, a0, b0), (t1, a1, b1) in zip(rows, rows[1:])
        if a1 == b0 and b1 == a0 and (t1 - t0) <= PINGPONG_S + 1e-9
    )
    return len(rows), n_pp


def summarize_algo(algo_dir: Path) -> dict[str, float]:
    ue_files = sorted((algo_dir / "ue-restricted").glob("UE-*.csv"), key=lambda p: int(p.stem.split("-")[1]))
    thr_sum = None
    lost = rx = lat_w = sat_lost = ideal_rx = 0.0
    hos: list[int] = []
    pps = 0
    ue_means: list[float] = []
    for f in ue_files:
        df = pd.read_csv(f, usecols=["Time", "GNodeB", "Throughput", "RxPacketsDiff", "LostPackets", "Latency"])
        thr = df["Throughput"].fillna(0.0).to_numpy()
        thr_sum = thr if thr_sum is None else thr_sum + thr
        ue_means.append(float(thr.mean()))
        rxp = df["RxPacketsDiff"].fillna(0.0)
        lost += df["LostPackets"].fillna(0.0).sum()
        rx += rxp.sum()
        lat_w += (df["Latency"].fillna(0.0) * rxp).sum()
        ideal = pd.read_csv(algo_dir / "ue-ideal" / f.name, usecols=["RxPacketsDiff", "LostPackets"])
        sat_lost += df["LostPackets"].fillna(0.0).sum() - ideal["LostPackets"].fillna(0.0).sum()
        ideal_rx += ideal["RxPacketsDiff"].fillna(0.0).sum()
        n_ho, n_pp = handover_stats(df["GNodeB"], df["Time"])
        hos.append(n_ho)
        pps += n_pp
    scen = pd.read_csv(algo_dir / "scenario.csv", usecols=["Throughput"])
    total_ho = sum(hos)
    return {
        "agg_thr_mbps": float(thr_sum.mean()) / 1e6,
        "loss_total_pct": 100.0 * lost / (rx + lost) if rx + lost else 0.0,
        "loss_sat_pct": 100.0 * sat_lost / ideal_rx if ideal_rx else 0.0,
        "latency_ms": 1e3 * lat_w / rx if rx else float("nan"),
        "ho_per_ue": float(np.mean(hos)),
        "pingpong_pct": 100.0 * pps / total_ho if total_ho else 0.0,
        "worst_ue_mbps": min(ue_means) / 1e6,
        "scen_thr_mbps": float(scen["Throughput"].mean()) / 1e6,
    }


def plot(df: pd.DataFrame, out_png: Path) -> None:
    panels = [
        ("agg_thr_mbps", "Aggregate throughput (Mbit/s)", False),
        ("loss_sat_pct", "Packet loss from gNB saturation (%)", False),
        ("latency_ms", "Average latency (ms, log scale)", True),
        ("ho_per_ue", "Handovers per UE (1000 s); A3 = CHO = 1.0", False),
        ("pingpong_pct", f"Ping-pong rate (% of HOs, return within {PINGPONG_S:g} s)", False),
        ("worst_ue_mbps", "Worst-UE mean throughput (Mbit/s)", False),
    ]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                         "xtick.color": "#555", "ytick.color": "#555"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), constrained_layout=True)
    for ax, (col, title, logy) in zip(axes.flat, panels):
        for (folder, label), color, marker in zip(ALGOS, COLORS, MARKERS):
            d = df[df.algorithm == folder].sort_values("n_ues")
            if d.empty:
                continue
            ax.plot(d.n_ues, d[col], color=color, lw=2, marker=marker, ms=5,
                    markeredgecolor="white", markeredgewidth=0.8, label=label)
        ax.set_title(title, loc="left", fontsize=9.5, color="#222")
        ax.set_xlabel("Number of UEs")
        if logy:
            ax.set_yscale("log")
        else:
            top = float(df[col].max())
            ax.set_ylim(0, top * 1.08 if top > 0 else 1.0)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ns = sorted(df.n_ues.unique())
        ax.set_xticks(ns if len(ns) <= 10 else [n for n in ns if n == ns[0] or n % 2 == 0])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in sorted(args.sweep.glob("nUE-*")):
        n = int(re.search(r"nUE-(\d+)", run.name).group(1))
        for folder, _ in ALGOS:
            algo_dir = run / "results" / folder
            if (algo_dir / "scenario.csv").is_file():
                rows.append({"n_ues": n, "algorithm": folder, **summarize_algo(algo_dir)})
    df = pd.DataFrame(rows).sort_values(["n_ues", "algorithm"])
    df.to_csv(args.out / "summary.csv", index=False, float_format="%.4f")
    plot(df, args.out / "metrics_vs_nues.png")
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

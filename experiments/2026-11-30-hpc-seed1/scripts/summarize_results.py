#!/usr/bin/env python3
"""Summarize the corrected-baseline run: every algorithm on the trace, for each N.

Inputs (under --outputs, as written by the Slurm stages):
  runs/baseline/<cost>/nUE-XX/results/<ALGO>/                 A3, CHO, SBGH, ideal-SBGH
  runs/ddqn/<cost>/nUE-XX/seed-S/train/results/DDQN/          DDQN, paper protocol (online test)
  runs/ddqn/<cost>/nUE-XX/seed-S/test-frozen/results/DDQN/    DDQN, frozen greedy test
  status/<stage>/<name>.json                                   task states

Outputs (under --out):
  runs.csv       one row per (run, algorithm): all metrics
  summary.csv    mean (and <metric>__min, __max, n over DDQN seeds) per (cost, N, algorithm)
  status.csv     task states
  summary.md     one table per metric: rows N, columns algorithms (the table view of the plots)
  metrics_<cost>.png

Metric definitions: agg_thr_mbps, loss_total_pct, loss_sat_pct, latency_ms, worst_ue_mbps, scen_thr_mbps come
from experiments/2026-11-01/scripts/summarize.py (definitions in its docstring; ours, the paper gives no
formulas). ho_per_ue_min, pingpong_share, dwell_median_s come from results/handover-metrics.csv
(handover_metrics.py). score = results/<ALGO>/scenario-score.txt.

Usage: python summarize_results.py --outputs <exp>/outputs --out <exp>/outputs/summary
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("summarize_2026_11_01", ROOT / "experiments/2026-11-01/scripts/summarize.py")
_s = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s)
summarize_algo = _s.summarize_algo

# (series id, label, color, linestyle, marker). Hues: validated categorical slots 1-5 of the dataviz
# reference palette (light). The two DDQN series share slot 5 and differ by line style and marker.
SERIES = [
    ("3GPP_A3", "A3 (Rel-15)", "#257de0", "-", "o"),
    ("3GPP_REL16_CHO", "CHO (Rel-16)", "#f47230", "-", "s"),
    ("SBGH", "SBGH", "#00b894", "-", "^"),
    ("ideal-SBGH", "ideal-SBGH", "#f2a600", "-", "D"),
    ("DDQN-online", "DDQN, paper protocol (online test)", "#ee7fac", "-", "v"),
    ("DDQN-frozen", "DDQN, frozen greedy test", "#ee7fac", "--", "X"),
]
LABEL = {sid: label for sid, label, *_ in SERIES}
METRICS = ["score", "agg_thr_mbps", "latency_ms", "loss_sat_pct", "loss_total_pct", "worst_ue_mbps",
           "ho_per_ue_min", "pingpong_share", "dwell_median_s", "ho_per_ue", "pingpong_pct", "scen_thr_mbps"]
TABLES = [("score", "Scenario score", "{:.0f}"), ("agg_thr_mbps", "Aggregate throughput (Mbit/s)", "{:.1f}"),
          ("latency_ms", "Mean latency (ms)", "{:.2f}"), ("loss_sat_pct", "Packet loss from gNB saturation (%)", "{:.2f}"),
          ("worst_ue_mbps", "Worst-UE mean throughput (Mbit/s)", "{:.1f}"),
          ("ho_per_ue_min", "Handovers per UE per minute", "{:.2f}"),
          ("pingpong_share", "Ping-pong share of handovers (< 1 s)", "{:.3f}"),
          ("dwell_median_s", "Median dwell time (s)", "{:.1f}")]
PANELS = [("agg_thr_mbps", "Aggregate throughput (Mbit/s)", False),
          ("loss_sat_pct", "Packet loss from gNB saturation (%)", False),
          ("latency_ms", "Mean latency (ms, log)", True),
          ("worst_ue_mbps", "Worst-UE mean throughput (Mbit/s)", False),
          ("ho_per_ue_min", "Handovers per UE per minute (log)", True),
          ("pingpong_share", "Ping-pong share of handovers (< 1 s)", False)]


def run_metrics(results: Path, algo: str) -> dict:
    d = results / algo
    m = summarize_algo(d)
    score = d / "scenario-score.txt"
    m["score"] = float(score.read_text().split()[0]) if score.is_file() else float("nan")
    hm = results / "handover-metrics.csv"
    if hm.is_file():
        h = pd.read_csv(hm)
        h = h[(h["algorithm"] == algo) & (h["ue"] == "all")]
        if len(h):
            m["ho_per_ue_min"] = float(h["handovers_per_ue_per_min"].iloc[0])
            m["pingpong_share"] = float(h["pingpong_share"].iloc[0])
            m["dwell_median_s"] = float(h["dwell_median_s"].iloc[0])
    return m


def collect(outputs: Path) -> pd.DataFrame:
    rows = []
    def add(results: Path, algo: str, series: str, **key) -> None:
        if (results / algo / "scenario.csv").is_file():
            rows.append({**key, "series": series, "path": str(results.parent.relative_to(outputs)),
                         **run_metrics(results, algo)})
    for r in sorted(outputs.glob("runs/baseline/*/nUE-*/results")):
        cost, n = r.parts[-3], int(r.parts[-2][4:])
        for algo, *_ in SERIES[:4]:
            add(r, algo, algo, cost=cost, n_ues=n, seed=np.nan)
    for r in sorted(outputs.glob("runs/ddqn/*/nUE-*/seed-*/*/results")):
        cost, n, seed, kind = r.parts[-5], int(r.parts[-4][4:]), int(r.parts[-3][5:]), r.parts[-2]
        series = {"train": "DDQN-online", "test-frozen": "DDQN-frozen"}.get(kind)
        if series:
            add(r, "DDQN", series, cost=cost, n_ues=n, seed=seed)
    return pd.DataFrame(rows)


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    assert not {f"{m}__{k}" for m in METRICS for k in ("min", "max")} & set(METRICS), "column name collision"
    out = []
    for (cost, n, sid), g in runs.groupby(["cost", "n_ues", "series"]):
        row = {"cost": cost, "n_ues": n, "series": sid, "n": len(g)}
        for m in METRICS:  # suffix "__": "ho_per_ue" + "_min" would overwrite the metric "ho_per_ue_min"
            if m in g:
                x = g[m].dropna().to_numpy(dtype=float)
                row[m] = x.mean() if len(x) else np.nan
                row[f"{m}__min"] = x.min() if len(x) else np.nan
                row[f"{m}__max"] = x.max() if len(x) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def plot(agg: pd.DataFrame, cost: str, out_png: Path) -> None:
    a = agg[agg["cost"] == cost]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                         "xtick.color": "#555", "ytick.color": "#555"})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    ns = sorted(a["n_ues"].unique())
    for ax, (m, title, logy) in zip(axes.flat, PANELS):
        for sid, label, color, ls, marker in SERIES:
            d = a[a["series"] == sid].sort_values("n_ues")
            if d.empty or m not in d or d[m].isna().all():
                continue
            y = d[m].to_numpy()
            err = np.vstack([y - d[f"{m}__min"].to_numpy(), d[f"{m}__max"].to_numpy() - y])
            ax.errorbar(d["n_ues"], y, yerr=err if (err > 0).any() else None, color=color, ls=ls, lw=2,
                        marker=marker, ms=7, markeredgecolor="white", markeredgewidth=1.0, capsize=3, label=label)
        ax.set_title(title, loc="left", fontsize=9.5, color="#222")
        ax.set_xlabel("Number of UEs")
        if logy:
            ax.set_yscale("log")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(ns if len(ns) <= 10 else [n for n in ns if n == ns[0] or n % 2 == 0])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def to_md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency of DataFrame.to_markdown()."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def metric_table(agg: pd.DataFrame, cost: str, metric: str, fmt: str) -> str:
    a = agg[agg["cost"] == cost]
    if metric not in a:
        return ""
    wide = a.pivot(index="n_ues", columns="series", values=metric)
    cols = [sid for sid, *_ in SERIES if sid in wide.columns]
    t = pd.DataFrame({"N": wide.index})
    for sid in cols:
        t[LABEL[sid]] = [("–" if pd.isna(v) else fmt.format(v)) for v in wide[sid].to_numpy()]
    return to_md(t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    status = pd.DataFrame([{"stage": f.parent.name, **json.loads(f.read_text())}
                           for f in sorted(a.outputs.glob("status/*/*.json"))])
    status.to_csv(a.out / "status.csv", index=False)
    md = ["# Corrected baselines on the Zenodo trace", "",
          "Generated by `scripts/summarize_results.py`. Code commit and versions: `provenance.txt`.",
          "DDQN, paper protocol: trained on the 100-fold thinned trace, tested online on the full trace "
          "(agents keep learning) [paper, Sec. V-A]. DDQN, frozen: the same trained agents, greedy, no updates.",
          "Both DDQN tests use the training trace (no held-out data in this run).", ""]
    if not status.empty:
        st = status.groupby(["stage", "state"]).size().unstack(fill_value=0).reset_index()
        md += ["## Task status", "", to_md(st), ""]
    runs = collect(a.outputs)
    if runs.empty:
        md.append("No finished runs found.")
        (a.out / "summary.md").write_text("\n".join(md) + "\n")
        print("[summarize] no runs")
        return
    runs.to_csv(a.out / "runs.csv", index=False, float_format="%.6g")
    agg = aggregate(runs)
    agg.to_csv(a.out / "summary.csv", index=False, float_format="%.6g")
    for cost in sorted(runs["cost"].unique()):
        plot(agg, cost, a.out / f"metrics_{cost}.png")
        md += [f"## Handover cost: {cost}", "", f"![metrics](metrics_{cost}.png)", ""]
        for m, title, fmt in TABLES:
            t = metric_table(agg, cost, m, fmt)
            if t:
                md += [f"### {title} (`{m}`)", "", t, ""]
    (a.out / "summary.md").write_text("\n".join(md) + "\n")
    print(f"[summarize] {len(runs)} run rows -> {a.out}")


if __name__ == "__main__":
    main()

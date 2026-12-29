#!/usr/bin/env python3
"""Compare all rules without a failure, with a failure from the start, and with a delayed failure.

Reads outputs/runs/<scenario>/baseline/nUE-XX/results/<ALGO>/ and
outputs/runs/<scenario>/ddqn/nUE-XX/seed-S/<policy>/results/DDQN/ (series.npz, scenario-score.txt,
handover-metrics.csv). Metric definitions: failure_metrics.py.
Writes outputs/summary/: runs.csv (one row per run), summary.md, throughput_vs_n.png, delayed_<scenario>_nUE-XX.png.
Exit 1 if a run is missing or a check fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from failure_metrics import EPS, align_rows, forward_mean, run_metrics, time_to_pass

BASE = {"3GPP_A3": "A3", "3GPP_REL16_CHO": "CHO", "SBGH": "SBGH", "ideal-SBGH": "ideal-SBGH"}
# Colors of 2026-11-28-hpc-baselines/scripts/summarize_results.py (validated palette); DDQN series differ by style.
STYLE = {"A3": ("#257de0", "-"), "CHO": ("#f47230", "-"), "SBGH": ("#00b894", "-"), "ideal-SBGH": ("#f2a600", "-"),
         "online-hold0": ("#ee7fac", "-"), "frozen-hold0": ("#ee7fac", "--"), "frozen-hold100": ("#7d4a9e", "--")}


# Largest rate of a failed cell in one row: 1 % of the largest row rate of the trace (979 Mbit/s, a burst after a
# gap; the usual rate is below 400 Mbit/s), plus rounding. A working cell gives hundreds of Mbit/s.
MAX_FAILED_CELL_MBPS = 11.0


def label(policy: str, interval: float) -> str:
    if "-hold" not in policy:
        return policy
    mode, k = policy.split("-hold")
    return f"DDQN {mode}, " + ("no stay" if k == "0" else f"{int(k) * interval:g} s stay")


def fmt(v, spec: str = "{:.1f}") -> str:
    return "–" if v is None or pd.isna(v) else ("never" if np.isinf(v) else spec.format(v))


def med(x: pd.Series) -> float:
    """Median over runs; inf (never) stays a value, NaN is dropped."""
    x = np.sort(x.dropna().to_numpy(dtype=float))
    if not len(x):
        return np.nan
    a, b = x[(len(x) - 1) // 2], x[len(x) // 2]
    return float(a) if a == b else float((a + b) / 2)


def load(results: Path, algo: str) -> tuple[dict, dict] | None:
    d = results / algo
    if not (d / "series.npz").is_file() or not (d / "scenario-score.txt").is_file():
        return None
    with np.load(d / "series.npz") as z:
        s = align_rows({k: z[k] for k in z.files}, algo)
    m = {"score": float((d / "scenario-score.txt").read_text().split()[0])}
    h = pd.read_csv(results / "handover-metrics.csv")
    h = h[(h["algorithm"] == algo) & (h["ue"] == "all")].iloc[0]
    m["ho_per_ue_min"], m["dwell_median_s"] = float(h["handovers_per_ue_per_min"]), float(h["dwell_median_s"])
    return s, m


def shortest_stay(gnb: np.ndarray, interval: float) -> float:
    """Shortest time between two handovers over all phones (the first and the last stay do not count)."""
    best = np.inf
    for g in gnb:
        g = g[g >= 0]
        ch = np.flatnonzero(np.diff(g)) + 1
        if len(ch) > 1:
            best = min(best, float(np.diff(ch).min()) * interval)
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--n-list", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--failed-cells", nargs="+", type=int, required=True)
    ap.add_argument("--interval", type=float, default=0.1)
    ap.add_argument("--cost", default="interruption")
    ap.add_argument("--sources", nargs="*", type=Path, default=[], help="outputs/ of the November runs, seed 0 and 1")
    ap.add_argument("--sweep-csv", type=Path)
    a = ap.parse_args()
    dt = a.interval
    fault = {s: None if s == "normal" else float(s.removeprefix("fault")) for s in a.scenarios}
    out = a.outputs / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows, problems, notes = [], [], []
    smooth: dict[tuple, np.ndarray] = {}   # 10 s mean aggregate throughput, for the figure
    checked_equal = 0

    for n in a.n_list:
        nn = f"nUE-{n:02d}"
        gnb_normal: dict[tuple, np.ndarray] = {}
        for scen in sorted(a.scenarios, key=lambda s: s != "normal"):
            base_thr = {}
            runs = [(a.outputs / "runs" / scen / "baseline" / nn / "results", algo, lab, -1) for algo, lab in BASE.items()]
            runs += [(a.outputs / "runs" / scen / "ddqn" / nn / f"seed-{sd}" / pol / "results", "DDQN", pol, sd)
                     for sd in a.seeds for pol in a.policies]
            for results, algo, rule, seed in runs:
                name = f"{scen} {nn} {rule}" + (f" seed {seed}" if seed >= 0 else "")
                got = load(results, algo)
                if got is None:
                    problems.append(f"{name}: no complete result")
                    continue
                s, m = got
                m.update(run_metrics(s, a.failed_cells, fault[scen], dt))
                ft, bad = fault[scen], np.isin(s["gnb"], a.failed_cells)
                if seed < 0:
                    base_thr[rule] = s["thr"]
                elif ft is not None:
                    for ref in ("A3", "SBGH"):
                        if ref in base_thr:
                            m[f"pass_{ref}_s"] = time_to_pass(s["thr"], base_thr[ref], s["time"], ft, dt)
                rows.append({"scenario": scen, "n_ues": n, "rule": rule, "seed": seed, **m})
                w = round(10 / dt)
                if s["thr"].shape[1] >= w:
                    smooth[(scen, n, rule, seed)] = forward_mean(s["thr"].sum(axis=0), w)[::10]

                # Checks
                hold = int(rule.split("-hold")[1]) * dt if seed >= 0 else 0
                if hold and shortest_stay(s["gnb"], dt) < hold - EPS:
                    problems.append(f"{name}: a stay is shorter than {hold:g} s")
                if ft is None:
                    gnb_normal[(rule, seed)] = s["gnb"]
                    continue
                after = s["time"] > ft + EPS
                peak = s["thr_ideal"][bad & after]
                if len(peak) and peak.max() > MAX_FAILED_CELL_MBPS:
                    problems.append(f"{name}: a failed cell delivers {peak.max():.1f} Mbit/s after the failure")
                if ft > 0 and (rule, seed) in gnb_normal:
                    before = ~after
                    if not np.array_equal(s["gnb"][:, before], gnb_normal[(rule, seed)][:, before]):
                        problems.append(f"{name}: decisions before the failure differ from the normal run")
                    checked_equal += 1

    if not rows:
        sys.exit("no results found")
    df = pd.DataFrame(rows)
    key = ["scenario", "n_ues"]
    sb = df[df["rule"] == "SBGH"].set_index(key)
    for col in ("score", "agg_thr_mbps"):
        df[f"{col}_vs_sbgh_pct"] = 100 * (df[col].to_numpy() / sb[col].reindex(pd.MultiIndex.from_frame(df[key])).to_numpy() - 1)
    if "normal" in a.scenarios:
        k3 = ["n_ues", "rule", "seed"]
        nor = df[df["scenario"] == "normal"].set_index(k3)["agg_thr_mbps"]
        df["kept_vs_normal_pct"] = 100 * df["agg_thr_mbps"].to_numpy() / nor.reindex(pd.MultiIndex.from_frame(df[k3])).to_numpy()
    df.to_csv(out / "runs.csv", index=False)
    notes.append(f"Decisions before the delayed failure compared with the normal run: {checked_equal} runs")

    # Scores of the normal scenario against the November runs (information only: the thread count differs).
    diffs = []
    for r in df[df["scenario"] == "normal"].itertuples():
        nn = f"nUE-{r.n_ues:02d}"
        if r.seed < 0 and a.sources:
            algo = {v: k for k, v in BASE.items()}[r.rule]
            f = a.sources[0] / "runs/baseline" / a.cost / nn / "results" / algo / "scenario-score.txt"
        elif r.rule == "frozen-hold0" and r.seed < len(a.sources):
            f = a.sources[r.seed] / "runs/ddqn" / a.cost / nn / f"seed-{r.seed}/test-frozen/results/DDQN/scenario-score.txt"
        else:
            continue
        if f.is_file():
            diffs.append(abs(r.score / float(f.read_text().split()[0]) - 1) * 100)
    if a.sweep_csv and a.sweep_csv.is_file():
        sw = pd.read_csv(a.sweep_csv)
        sw = sw[(sw["cost"] == a.cost) & (sw["hold_s"] > 0)]
        for r in sw.itertuples():
            q = df[(df["scenario"] == "normal") & (df["n_ues"] == r.n_ues) & (df["seed"] == r.seed)
                   & (df["rule"] == f"frozen-hold{round(r.hold_s / dt)}")]
            if len(q):
                diffs.append(abs(q["score"].iloc[0] / r.score - 1) * 100)
    notes.append(f"Normal scores vs the November runs: {len(diffs)} runs, largest difference {max(diffs):.4f} %" if diffs
                 else "Normal scores vs the November runs: no files found")

    rules = [*BASE.values(), *a.policies]
    L = ["# Baselines with and without the cell failure of the base paper", "",
         f"Failed cells: {', '.join(map(str, a.failed_cells))}. Handover cost: {a.cost}. N = {', '.join(map(str, a.n_list))}. "
         f"DDQN seeds: {', '.join(map(str, a.seeds))}.",
         "Values are medians over the listed N and seeds, unless a table gives N. The DDQN was trained without a failure, "
         "on a sample of this same trace.", ""]

    def table(d: pd.DataFrame, cols: list[tuple[str, str, str]]) -> None:
        cols = [c for c in cols if c[0] in d]
        L.append("| Rule | " + " | ".join(c[1] for c in cols) + " |")
        L.append("|---" * (len(cols) + 1) + "|")
        for r in rules:
            g = d[d["rule"] == r]
            if len(g):
                L.append(f"| {label(r, dt)} | " + " | ".join(fmt(med(g[c]), spec) for c, _, spec in cols) + " |")
        L.append("")

    delayed = [("data_30s_mb", "Data per phone in 30 s (MB)", "{:.0f}"),
               ("data_30s_affected_mb", "Same, affected phones (MB)", "{:.0f}"),
               ("pre_30s_affected_mb", "Affected phones, 30 s at the earlier level (MB)", "{:.0f}"),
               ("leave_median_s", "Time to leave the failed cell (s)", "{:.1f}"),
               ("recover_median_s", "Time to 90 % of the earlier level (s)", "{:.1f}"),
               ("recovered_30s_share", "Recovered within 30 s (share)", "{:.2f}"),
               ("on_failed_30s", "Phone-time on failed cells, 30 s (share)", "{:.3f}"),
               ("on_failed_after", "Same, until the end (share)", "{:.3f}"),
               ("entries_per_ue_min", "Moves into failed cells (/phone/min)", "{:.2f}"),
               ("pass_A3_s", "Time to reach A3 (s)", "{:.0f}"), ("pass_SBGH_s", "Time to reach SBGH (s)", "{:.0f}")]
    for scen in a.scenarios:
        d = df[df["scenario"] == scen]
        ft = fault[scen]
        L += [f"## {'No failure' if ft is None else 'Failure from the start' if ft == 0 else f'Failure at {ft:g} s'} (`{scen}`)", ""]
        table(d, [("agg_thr_mbps", "Throughput, all phones (Mbit/s)", "{:.0f}"),
                  ("agg_thr_mbps_vs_sbgh_pct", "vs SBGH (%)", "{:+.1f}"),
                  ("score_vs_sbgh_pct", "Received data (score) vs SBGH (%)", "{:+.1f}")]
              + ([] if ft is None else [("kept_vs_normal_pct", "Kept vs no failure (%)", "{:.0f}"),
                                        ("on_failed_after", "Phone-time on failed cells (share)", "{:.3f}")])
              + [("latency_ms", "Mean latency (ms)", "{:.0f}"), ("ho_per_ue_min", "Handovers /phone/min", "{:.2f}")])
        if ft:
            L += ["### After the failure", ""]
            table(d, delayed)
            if 10 in a.n_list:
                L += ["### After the failure, N = 10 (the paper's case)", ""]
                table(d[d["n_ues"] == 10], delayed)
        L += ["### Throughput per N (Mbit/s, mean over seeds)", "",
              "| N | " + " | ".join(label(r, dt) for r in rules) + " |", "|---" * (len(rules) + 1) + "|"]
        for n in a.n_list:
            L.append(f"| {n} | " + " | ".join(fmt(d[(d["n_ues"] == n) & (d["rule"] == r)]["agg_thr_mbps"].mean(), "{:.0f}")
                                             for r in rules) + " |")
        L.append("")
    L += ["## Checks", "", *[f"- {x}" for x in notes], "", "## Problems", "", *([f"- {p}" for p in problems] or ["None."])]
    (out / "summary.md").write_text("\n".join(L) + "\n")

    # Figures
    shown = [r for r in STYLE if r in set(df["rule"]) and r != "ideal-SBGH"]
    fig, axes = plt.subplots(1, len(a.scenarios), figsize=(4.6 * len(a.scenarios), 4.2), sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, scen in zip(axes[0], a.scenarios):
        for r in shown:
            g = df[(df["scenario"] == scen) & (df["rule"] == r)].groupby("n_ues")["agg_thr_mbps"]
            c, ls = STYLE[r]
            ax.plot(g.mean().index, g.mean() / 1e3, color=c, ls=ls, lw=2, marker="o", ms=5, label=label(r, dt))
        ax.set(title=scen, xlabel="Number of phones")
    axes[0][0].set_ylabel("Throughput, all phones (Gbit/s)")
    axes[0][0].legend(fontsize=8, frameon=False)
    for ax in axes[0]:
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "throughput_vs_n.png", dpi=150)
    plt.close(fig)
    for scen in [s for s in a.scenarios if fault[s]]:
        n = 10 if 10 in a.n_list else a.n_list[0]
        fig, axes = plt.subplots(1, len(a.seeds), figsize=(6.5 * len(a.seeds), 4.2), sharey=True,
                                 constrained_layout=True, squeeze=False)
        for ax, sd in zip(axes[0], a.seeds):
            for r in shown:
                y = smooth.get((scen, n, r, -1 if r in BASE.values() else sd))
                if y is not None:
                    c, ls = STYLE[r]
                    ax.plot(np.arange(len(y)) * 10 * dt + 10, y / 1e3, color=c, ls=ls, lw=1.6, label=label(r, dt))
            ax.axvline(fault[scen], color="#555", lw=1, ls=":")
            ax.set(title=f"{n} phones, DDQN seed {sd} (mean of the previous 10 s)", xlabel="Time (s)")
            ax.grid(True, color="#e6e6e6", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0][0].set_ylabel("Throughput, all phones (Gbit/s)")
        axes[0][-1].legend(fontsize=8, frameon=False)
        fig.savefig(out / f"delayed_{scen}_nUE-{n:02d}.png", dpi=150)
        plt.close(fig)

    print(f"[analyze] {len(df)} runs -> {out / 'summary.md'}; {len(problems)} problem(s)")
    for p in problems:
        print(f"[analyze] {p}", file=sys.stderr)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

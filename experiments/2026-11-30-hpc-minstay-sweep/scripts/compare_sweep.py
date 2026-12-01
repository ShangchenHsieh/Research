#!/usr/bin/env python3
"""Compare the frozen DDQN under several minimum stays (holds) with the frozen DDQN without a hold and SBGH.

For each (cost, seed, N) it reads:
  hold K:  <outputs>/runs/ddqn/<cost>/nUE-XX/seed-S/test-frozen-minstay<K>/results/
  hold 0:  <source>/runs/ddqn/<cost>/nUE-XX/seed-S/test-frozen/results/      (same agents, no hold)
  SBGH:    <source>/runs/baseline/<cost>/nUE-XX/results/
From each: scenario-score.txt, the "all" row of handover-metrics.csv, and the per-UE traces
(<algo>/ue-ideal/UE-*.csv) for the minimum dwell time and the return share. Both use handover_stats() from
the simulator, so the definitions are the same as in handover-metrics.csv.

Writes <outputs>/summary/sweep.csv (one row per cost, seed, N, policy) and sweep.md.
Exit 1 if a task is missing or failed, or if a stay between two handovers is shorter than its hold.

Usage: python compare_sweep.py --outputs <exp>/outputs --source <run>/outputs --src <simulator src>
         --min-stays 10 20 50 100 --costs interruption --n-list 4 8 12 16 20 --seeds 0
         [--interval 0.1] [--return-window 10] [--prev-compare <2026-11-30-hpc-minstay>/outputs/summary/compare.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


def read(results: Path, algo: str, interval: float, window: float, handover_stats) -> dict:
    """Score and handover metrics of one algorithm in one results folder (NaN where a file is missing)."""
    m = {"score": np.nan, "ho_per_ue_min": np.nan, "dwell_median_s": np.nan, "dwell_p10_s": np.nan,
         "dwell_min_s": np.nan, "return_share": np.nan}
    score = results / algo / "scenario-score.txt"
    if score.is_file():
        m["score"] = float(score.read_text().split()[0])
    hm = results / "handover-metrics.csv"
    if hm.is_file():
        h = pd.read_csv(hm)
        h = h[(h["algorithm"] == algo) & (h["ue"] == "all")]
        if len(h):
            for key, col in [("ho_per_ue_min", "handovers_per_ue_per_min"), ("dwell_median_s", "dwell_median_s"),
                             ("dwell_p10_s", "dwell_p10_s")]:
                m[key] = float(h[col].iloc[0])
    files = sorted((results / algo / "ue-ideal").glob("UE-*.csv"))
    if files:
        dwell, handovers, returns = [], 0, 0
        for f in files:
            s = handover_stats(pd.read_csv(f, usecols=["GNodeB"])["GNodeB"], interval, window)
            dwell += s["dwell_s"]
            handovers += s["handovers"]
            returns += s["pingpongs"]   # A -> B -> A with a stay on B shorter than `window`
        m["dwell_min_s"] = float(min(dwell)) if dwell else np.nan
        m["return_share"] = returns / handovers if handovers else 0.0
    return m


def task_states(outputs: Path) -> dict[str, str]:
    states = {}
    for f in sorted((outputs / "status" / "sweep").glob("*.json")):
        try:
            states[f.stem] = json.loads(f.read_text())["state"]
        except (OSError, ValueError, KeyError):
            states[f.stem] = "unreadable"
    return states


def fmt(v, spec: str) -> str:
    return "–" if v is None or pd.isna(v) else spec.format(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True, help="5g-handover-sim/handover-simulator/src")
    ap.add_argument("--min-stays", nargs="+", type=int, required=True)
    ap.add_argument("--costs", nargs="+", required=True)
    ap.add_argument("--n-list", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--interval", type=float, default=0.1, help="trace interval (s)")
    ap.add_argument("--return-window", type=float, default=10.0, help="s; window of the return share")
    ap.add_argument("--prev-compare", type=Path, help="compare.csv of the 1 s run, to cross-check the 1 s scores")
    a = ap.parse_args()

    warnings.filterwarnings("ignore", message="Mean of empty slice")  # policies without a stay between two HOs
    sys.path.insert(0, str(a.src))
    from handover_metrics import handover_stats

    holds = [(0, "DDQN, no hold")] + [(k, f"DDQN, hold {k * a.interval:g} s") for k in a.min_stays]
    rows, problems, notes = [], [], []
    states = task_states(a.outputs)
    for cost in a.costs:
        for seed in a.seeds:
            for n in a.n_list:
                nn = f"nUE-{n:02d}"
                src = a.source / "runs/ddqn" / cost / nn / f"seed-{seed}"
                base = a.source / "runs/baseline" / cost / nn / "results"
                key = {"cost": cost, "seed": seed, "n_ues": n}
                sbgh = read(base, "SBGH", a.interval, a.return_window, handover_stats)
                rows.append({**key, "policy": "SBGH", "hold_s": np.nan, **sbgh})
                for k, label in holds:
                    if k == 0:
                        res = src / "test-frozen" / "results"
                    else:
                        name = f"hold{k}-{cost}-n{n:02d}-s{seed}"
                        if states.get(name) != "ok":
                            problems.append(f"{name}: {states.get(name, 'MISSING')}")
                        res = a.outputs / "runs/ddqn" / cost / nn / f"seed-{seed}" / f"test-frozen-minstay{k}" / "results"
                    rows.append({**key, "policy": label, "hold_s": k * a.interval,
                                 **read(res, "DDQN", a.interval, a.return_window, handover_stats)})
    df = pd.DataFrame(rows)
    grp = ["cost", "seed", "n_ues"]
    sb = df[df["policy"] == "SBGH"].set_index(grp)["score"]
    h0 = df[df["policy"] == "DDQN, no hold"].set_index(grp)["score"]
    idx = pd.MultiIndex.from_frame(df[grp])
    df["gain_vs_sbgh_pct"] = 100 * (df["score"].to_numpy() / sb.reindex(idx).to_numpy() - 1)
    df["change_vs_no_hold_pct"] = 100 * (df["score"].to_numpy() / h0.reindex(idx).to_numpy() - 1)
    df.loc[df["policy"] == "SBGH", "change_vs_no_hold_pct"] = np.nan

    # The rule must hold: no stay between two handovers shorter than the hold.
    for _, r in df[df["hold_s"] > 0].iterrows():
        if pd.isna(r["dwell_min_s"]):
            if not pd.isna(r["dwell_p10_s"]) and r["dwell_p10_s"] < r["hold_s"] - 1e-9:
                problems.append(f"hold {r['hold_s']:g} s, {r['cost']} N={r['n_ues']} s{r['seed']}: "
                                f"dwell p10 {r['dwell_p10_s']:.2f} s < hold (no traces for the minimum)")
        elif r["dwell_min_s"] < r["hold_s"] - 1e-9:
            problems.append(f"hold {r['hold_s']:g} s, {r['cost']} N={r['n_ues']} s{r['seed']}: "
                            f"shortest stay {r['dwell_min_s']:.2f} s < hold")

    # Cross-check: the 1 s scores must equal those of the earlier 1 s run (same agents, same command).
    if a.prev_compare and a.prev_compare.is_file() and 10 in a.min_stays:
        prev = pd.read_csv(a.prev_compare).set_index(grp)["score_minstay"]
        cur = df[df["policy"] == f"DDQN, hold {10 * a.interval:g} s"].set_index(grp)["score"]
        both = pd.concat([cur.rename("now"), prev.rename("prev")], axis=1, join="inner").dropna()
        if len(both):
            d = (both["now"] / both["prev"] - 1).abs().max() * 100
            notes.append(f"1 s scores vs `{a.prev_compare}`: {len(both)} tasks, max difference {d:.4f} %"
                         + (" (identical)" if d == 0 else ""))
        else:
            notes.append(f"1 s cross-check: no common tasks in `{a.prev_compare}`")
    else:
        notes.append("1 s cross-check skipped (no --prev-compare file)")

    out = a.outputs / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "sweep.csv", index=False)

    w = f"{a.return_window:g}"
    order = ["SBGH"] + [lbl for _, lbl in holds]
    lines = [f"# Frozen DDQN with a minimum stay: sweep over holds {', '.join(f'{k * a.interval:g}' for k in a.min_stays)} s",
             "", f"Source run (agents, frozen test without a hold, SBGH): `{a.source}`.",
             "Score = total received data (scenario-score.txt). Gain = score / SBGH score - 1. "
             "Change = score / score without a hold - 1.",
             f"Dwell = time on one gNB between two handovers. Return share = share of handovers that go back to "
             f"the previous gNB within {w} s. The agents were trained without a hold.", ""]
    for cost, g in df.groupby("cost"):
        ns = sorted(g["n_ues"].unique())
        lines += [f"## Handover cost: {cost}", "",
                  f"### Summary over N = {', '.join(map(str, ns))} (median, range over N)", "",
                  "| policy | gain vs SBGH % | change vs no hold % | HO/UE/min | median dwell s | shortest stay s "
                  f"| return share ({w} s) |", "|---|---|---|---|---|---|---|"]
        for pol in order:
            p = g[g["policy"] == pol]
            if not len(p):
                continue
            gain = p["gain_vs_sbgh_pct"]
            gain_s = "–" if pol == "SBGH" else (
                f"{gain.median():+.1f} ({gain.min():+.1f} to {gain.max():+.1f})" if gain.notna().any() else "–")
            lines.append(f"| {pol} | {gain_s} | {fmt(p['change_vs_no_hold_pct'].median(), '{:+.2f}')} | "
                         f"{fmt(p['ho_per_ue_min'].median(), '{:.2f}')} | {fmt(p['dwell_median_s'].median(), '{:.1f}')} | "
                         f"{fmt(p['dwell_min_s'].min(), '{:.1f}')} | {fmt(p['return_share'].median(), '{:.3f}')} |")
        for metric, title, spec in [("gain_vs_sbgh_pct", "Gain vs SBGH (%) per N", "{:+.1f}"),
                                    ("ho_per_ue_min", "Handovers per UE per minute per N", "{:.2f}"),
                                    ("dwell_median_s", "Median dwell time (s) per N", "{:.1f}")]:
            cols = [c for c in order if not (metric == "gain_vs_sbgh_pct" and c == "SBGH")]
            lines += ["", f"### {title}", "", "| N | seed | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
            piv = g.pivot_table(index=["seed", "n_ues"], columns="policy", values=metric, dropna=False)
            for (seed, n), r in piv.iterrows():
                lines.append(f"| {n} | {seed} | " + " | ".join(fmt(r.get(c), spec) for c in cols) + " |")
        lines.append("")
    lines += ["## Checks", ""] + [f"- {x}" for x in notes]
    lines += ["", "## Problems", ""] + ([f"- {p}" for p in problems] or ["None."])
    (out / "sweep.md").write_text("\n".join(lines) + "\n")
    print(f"[compare] {len(df)} rows -> {out / 'sweep.md'}; {len(problems)} problem(s)")
    for x in notes:
        print(f"[compare] {x}")
    for p in problems:
        print(f"[compare] {p}", file=sys.stderr)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

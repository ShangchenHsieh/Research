#!/usr/bin/env python3
"""Compare the frozen DDQN test with and without min stay, against SBGH and A3 of the source run.

For each (cost, seed, N) it reads:
  new:    <outputs>/runs/ddqn/<cost>/nUE-XX/seed-S/test-frozen-minstay<K>/results/
  frozen: <source>/runs/ddqn/<cost>/nUE-XX/seed-S/test-frozen/results/        (same agents, no min stay)
  SBGH, A3: <source>/runs/baseline/<cost>/nUE-XX/results/
and from each: scenario-score.txt and the "all" row of handover-metrics.csv.

Writes <outputs>/summary/compare.csv and compare.md. Exit 1 if a min-stay task is missing or failed.

Usage: python compare_minstay.py --outputs <exp>/outputs --source <run>/outputs --min-stay 10
         --costs latency interruption --n-list 1 2 ... 20 --seeds 0 [--interval 0.1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read(results: Path, algo: str) -> dict:
    """Score and handover metrics of one algorithm in one results folder (NaN if missing)."""
    m = {"score": np.nan, "ho_per_ue_min": np.nan, "pingpong_share": np.nan,
         "dwell_median_s": np.nan, "dwell_p10_s": np.nan}
    score = results / algo / "scenario-score.txt"
    if score.is_file():
        m["score"] = float(score.read_text().split()[0])
    hm = results / "handover-metrics.csv"
    if hm.is_file():
        h = pd.read_csv(hm)
        h = h[(h["algorithm"] == algo) & (h["ue"] == "all")]
        if len(h):
            m["ho_per_ue_min"] = float(h["handovers_per_ue_per_min"].iloc[0])
            m["pingpong_share"] = float(h["pingpong_share"].iloc[0])
            m["dwell_median_s"] = float(h["dwell_median_s"].iloc[0])
            m["dwell_p10_s"] = float(h["dwell_p10_s"].iloc[0])
    return m


def task_states(outputs: Path) -> dict[str, str]:
    states = {}
    for f in sorted((outputs / "status" / "minstay").glob("*.json")):
        try:
            states[f.stem] = json.loads(f.read_text())["state"]
        except (OSError, ValueError, KeyError):
            states[f.stem] = "unreadable"
    return states


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--min-stay", type=int, required=True)
    ap.add_argument("--costs", nargs="+", required=True)
    ap.add_argument("--n-list", nargs="+", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--interval", type=float, default=0.1, help="trace interval (s)")
    a = ap.parse_args()

    k = a.min_stay
    rows, problems = [], []
    states = task_states(a.outputs)
    for cost in a.costs:
        for seed in a.seeds:
            for n in a.n_list:
                nn = f"nUE-{n:02d}"
                name = f"minstay{k}-{cost}-n{n:02d}-s{seed}"
                if states.get(name) != "ok":
                    problems.append(f"{name}: {states.get(name, 'MISSING')}")
                ddqn = a.outputs / "runs/ddqn" / cost / nn / f"seed-{seed}"
                src = a.source / "runs/ddqn" / cost / nn / f"seed-{seed}"
                base = a.source / "runs/baseline" / cost / nn / "results"
                new = read(ddqn / f"test-frozen-minstay{k}" / "results", "DDQN")
                old = read(src / "test-frozen" / "results", "DDQN")
                sbgh, a3 = read(base, "SBGH"), read(base, "3GPP_A3")
                rows.append({
                    "cost": cost, "seed": seed, "n_ues": n,
                    "score_frozen": old["score"], "score_minstay": new["score"],
                    "score_change_pct": 100 * (new["score"] / old["score"] - 1),
                    "score_sbgh": sbgh["score"], "score_a3": a3["score"],
                    "gain_vs_sbgh_frozen_pct": 100 * (old["score"] / sbgh["score"] - 1),
                    "gain_vs_sbgh_minstay_pct": 100 * (new["score"] / sbgh["score"] - 1),
                    "ho_per_ue_min_frozen": old["ho_per_ue_min"], "ho_per_ue_min_minstay": new["ho_per_ue_min"],
                    "pingpong_frozen": old["pingpong_share"], "pingpong_minstay": new["pingpong_share"],
                    "dwell_median_frozen_s": old["dwell_median_s"], "dwell_median_minstay_s": new["dwell_median_s"],
                    "dwell_p10_minstay_s": new["dwell_p10_s"],
                })
    df = pd.DataFrame(rows)
    out = a.outputs / "summary"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "compare.csv", index=False)

    # Check that the rule worked: no stay between two handovers can be shorter than min_stay intervals.
    hold = k * a.interval
    short = df[df["dwell_p10_minstay_s"] < hold - 1e-9]
    for _, r in short.iterrows():
        problems.append(f"min stay not enforced? {r['cost']} N={r['n_ues']} s{r['seed']}: "
                        f"dwell p10 {r['dwell_p10_minstay_s']:.2f} s < {hold:g} s")

    lines = [f"# Frozen DDQN with min stay = {k} intervals ({hold:g} s)", "",
             f"Source run (agents, frozen test without min stay, baselines): `{a.source}`.",
             "Score = total received data (scenario-score.txt). Gain = score / SBGH score - 1.", ""]
    big = df[df["n_ues"] >= 8]
    lines += ["## Headline (N >= 8, median over N and seeds)", "",
              "| cost | gain vs SBGH, frozen | gain vs SBGH, min stay | score change | HO/UE/min frozen -> min stay |",
              "|---|---|---|---|---|"]
    for cost, g in big.groupby("cost"):
        lines.append(f"| {cost} | {g['gain_vs_sbgh_frozen_pct'].median():.1f} % | "
                     f"{g['gain_vs_sbgh_minstay_pct'].median():.1f} % | {g['score_change_pct'].median():.1f} % | "
                     f"{g['ho_per_ue_min_frozen'].median():.1f} -> {g['ho_per_ue_min_minstay'].median():.1f} |")
    cols = [("n_ues", "N", "{:d}"), ("seed", "seed", "{:d}"),
            ("score_a3", "A3", "{:.0f}"), ("score_sbgh", "SBGH", "{:.0f}"),
            ("score_frozen", "DDQN frozen", "{:.0f}"), ("score_minstay", f"DDQN min stay {k}", "{:.0f}"),
            ("score_change_pct", "change %", "{:+.1f}"),
            ("gain_vs_sbgh_frozen_pct", "gain vs SBGH % (frozen)", "{:+.1f}"),
            ("gain_vs_sbgh_minstay_pct", "gain vs SBGH % (min stay)", "{:+.1f}"),
            ("ho_per_ue_min_frozen", "HO/UE/min (frozen)", "{:.2f}"),
            ("ho_per_ue_min_minstay", "HO/UE/min (min stay)", "{:.2f}"),
            ("pingpong_frozen", "ping-pong (frozen)", "{:.3f}"),
            ("pingpong_minstay", "ping-pong (min stay)", "{:.3f}"),
            ("dwell_median_minstay_s", "median dwell s (min stay)", "{:.1f}"),
            ("dwell_p10_minstay_s", "p10 dwell s (min stay)", "{:.1f}")]
    for cost, g in df.groupby("cost"):
        lines += ["", f"## Handover cost: {cost}", "",
                  "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
        for _, r in g.sort_values(["seed", "n_ues"]).iterrows():
            cells = []
            for key, _, fmt in cols:
                v = r[key]
                cells.append("–" if pd.isna(v) else fmt.format(int(v) if fmt == "{:d}" else v))
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Problems", ""] + ([f"- {p}" for p in problems] or ["None."])
    (out / "compare.md").write_text("\n".join(lines) + "\n")
    print(f"[compare] {len(df)} rows -> {out / 'compare.md'}; {len(problems)} problem(s)")
    for p in problems:
        print(f"[compare] {p}", file=sys.stderr)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

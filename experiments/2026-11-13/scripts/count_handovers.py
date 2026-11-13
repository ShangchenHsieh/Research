#!/usr/bin/env python3
"""Count serving-cell changes per UE for A3 and CHO in one replay run.

A handover is a change of the GNodeB column between two intervals. The first attach
(no cell -> first cell) is not a handover. A ping-pong is A->B followed by B->A within
PINGPONG_S seconds (same definition as experiments/2026-11-01/scripts/summarize.py).

Usage:
  python count_handovers.py --run <out>/nUE-02 [--baseline <earlier out>/nUE-02] [--csv out.csv]

Exit code 1 if A3 or CHO has no UE with two or more handovers.
"""
from __future__ import annotations

import argparse
import filecmp
import sys
from pathlib import Path

import pandas as pd

LATCHED_ALGOS = ("3GPP_A3", "3GPP_REL16_CHO")
UNCHANGED_ALGOS = ("SBGH", "ideal-SBGH")
PINGPONG_S = 1.0


def list_handovers(ue_csv: Path) -> list[tuple[float, int, int]]:
    """Return (time, source gNB, target gNB) for each serving-cell change."""
    df = pd.read_csv(ue_csv, usecols=["Time", "GNodeB"]).dropna()
    prev = df["GNodeB"].shift()
    changed = df[(df["GNodeB"] != prev) & prev.notna()]
    return [(float(t), int(prev[i]), int(g)) for i, t, g in zip(changed.index, changed["Time"], changed["GNodeB"])]


def count_pingpongs(hos: list[tuple[float, int, int]]) -> int:
    return sum(
        1
        for (t0, a0, b0), (t1, a1, b1) in zip(hos, hos[1:])
        if a1 == b0 and b1 == a0 and (t1 - t0) <= PINGPONG_S + 1e-9
    )


def ue_files(run: Path, algo: str) -> list[Path]:
    files = sorted((run / "results" / algo / "ue-ideal").glob("UE-*.csv"), key=lambda p: int(p.stem.split("-")[1]))
    if not files:
        raise FileNotFoundError(f"no UE files for {algo} under {run}")
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="replay run folder (contains results/)")
    ap.add_argument("--baseline", type=Path, help="earlier run folder with the same N, for before/after")
    ap.add_argument("--csv", type=Path, help="write the per-UE table to this file")
    args = ap.parse_args()

    rows = []
    for algo in LATCHED_ALGOS:
        for f in ue_files(args.run, algo):
            hos = list_handovers(f)
            row = {
                "algo": algo,
                "ue": f.stem,
                "ho_after": len(hos),
                "pingpong_after": count_pingpongs(hos),
                "first_hos_after": "; ".join(f"t={t:.1f}s {s}->{d}" for t, s, d in hos[:4]),
            }
            if args.baseline is not None:
                row["ho_before"] = len(list_handovers(args.baseline / "results" / algo / "ue-ideal" / f.name))
            rows.append(row)
    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(table.to_string(index=False))
    if args.csv is not None:
        table.to_csv(args.csv, index=False)

    print()
    ok = True
    for algo, g in table.groupby("algo", sort=False):
        line = f"{algo}: HO/UE after min/mean/max = {g.ho_after.min()}/{g.ho_after.mean():.1f}/{g.ho_after.max()}"
        if "ho_before" in g:
            line += f" | before = {g.ho_before.min()}/{g.ho_before.mean():.1f}/{g.ho_before.max()}"
        multi = int((g.ho_after >= 2).sum())
        line += f" | UEs with >= 2 HOs: {multi}/{len(g)}"
        print(line)
        ok &= multi > 0

    if args.baseline is not None:
        for algo in UNCHANGED_ALGOS:
            a, b = args.run / "results" / algo, args.baseline / "results" / algo
            if not (a.is_dir() and b.is_dir()):
                print(f"{algo}: not compared (missing folder)")
                continue
            names = sorted(p.relative_to(a) for p in a.rglob("*.csv"))
            same = all(filecmp.cmp(a / n, b / n, shallow=False) for n in names)
            print(f"{algo}: {len(names)} CSV files {'identical to' if same else 'DIFFER from'} baseline")

    print("SMOKE TEST", "PASS" if ok else "FAIL", "(A3 and CHO each have a UE with >= 2 handovers)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

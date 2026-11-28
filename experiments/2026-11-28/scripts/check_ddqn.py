#!/usr/bin/env python3
"""Check the DDQN smoke outputs of this branch.

1. --run vs --reference (2026-11-13 ddqn-smoke-clean): same output files, same CSV columns in the
   same order (gnb/: same set), same row counts. Values differ on purpose (RSRP bins, learning rate, schedule).
2. Handover metrics of both runs (handover_metrics.py, also applied to the reference).
3. --options run (interruption 20 ms, min_stay 2): every dwell >= min_stay intervals, and on each
   handover row Throughput = 0.8 x the raw trace throughput of the serving gNB.

Usage: python check_ddqn.py --src <repo>/handover-simulator/src --dataset <zenodo>/dataset \
    --run <out>/ddqn-default --reference <2026-11-13>/ddqn-smoke-clean --options <out>/ddqn-options
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--src", "--dataset", "--run", "--reference", "--options"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--min-stay", type=int, default=2)
    ap.add_argument("--t-int", type=float, default=0.02)
    args = ap.parse_args()
    sys.path.insert(0, str(args.src))
    from handover_metrics import write_handover_metrics

    ok = True
    run, ref = args.run / "results/DDQN", args.reference / "results/DDQN"
    files = lambda d: {p.relative_to(d) for p in d.rglob("*") if p.is_file() and p.suffix != ".png"}
    fr, fn = files(ref), files(run)
    print(f"files only in reference: {sorted(map(str, fr - fn)) or 'none'}; only in run: {sorted(map(str, fn - fr)) or 'none'}")
    ok &= fr <= fn
    n_csv = 0
    for rel in sorted(fr & fn):
        if rel.suffix != ".csv":
            continue
        a, b = pd.read_csv(ref / rel), pd.read_csv(run / rel)
        # gnb/*.csv: simulate_gnb takes the column order from the first row's dict, which differs when no
        # UE is connected in the first interval (decision-dependent, existing behaviour): compare sets.
        same_cols = set(a.columns) == set(b.columns) if rel.parts[0] == "gnb" else list(a.columns) == list(b.columns)
        if not same_cols or len(a) != len(b):
            print(f"FAIL {rel}: columns or rows differ"); ok = False
        n_csv += 1
    print(f"{n_csv} CSV files: same columns (order) and row counts" if ok else "column/row mismatch")

    with tempfile.TemporaryDirectory() as tmp:  # reference has no metrics file; do not write into it
        shutil.copytree(ref / "ue-ideal", Path(tmp) / "DDQN" / "ue-ideal")
        m_ref = pd.read_csv(write_handover_metrics(tmp, 0.1))
    for name, m in (("reference (2026-11-13 code)", m_ref),
                    ("this branch, defaults", pd.read_csv(args.run / "results/handover-metrics.csv")),
                    ("this branch, interruption + min_stay 2 + frozen", pd.read_csv(args.options / "results/handover-metrics.csv"))):
        t = m[m["ue"] == "all"].iloc[0]
        print(f"{name}: HO {t.handovers}, {t.handovers_per_ue_per_min:.1f}/UE/min, ping-pong {t.pingpongs} "
              f"({t.pingpong_share:.0%}), dwell median {t.dwell_median_s:.1f} s, p10 {t.dwell_p10_s:.1f} s")

    # options run
    n_ho = 0
    for f in sorted((args.options / "results/DDQN/ue-ideal").glob("UE-*.csv")):
        ue = int(f.stem.split("-")[1])
        d = pd.read_csv(f)
        g = d["GNodeB"].to_numpy()
        change = np.flatnonzero(g[1:] != g[:-1]) + 1
        runs = np.diff(np.concatenate([[0], change, [len(g)]]))
        if len(runs) > 2 and runs[1:-1].min() < args.min_stay:
            print(f"FAIL UE-{ue}: a stay shorter than {args.min_stay} intervals"); ok = False
        for i in change:
            raw = pd.read_csv(args.dataset / str(ue) / str(int(g[i])) / "traces.csv", usecols=["RxBytes"])["RxBytes"]
            raw_thr = (raw.iloc[i] - (raw.iloc[i - 1] if i > 0 else 0)) * 8 / 0.1
            if not np.isclose(d["Throughput"].iloc[i], (1 - args.t_int / 0.1) * raw_thr, rtol=1e-9):
                print(f"FAIL UE-{ue} row {i}: {d['Throughput'].iloc[i]} vs 0.8 x {raw_thr}"); ok = False
            n_ho += 1
    print(f"options run: {n_ho} handover rows checked (throughput x{1 - args.t_int / 0.1:.1f}, stays >= {args.min_stay})")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

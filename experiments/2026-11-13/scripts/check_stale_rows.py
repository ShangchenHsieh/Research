#!/usr/bin/env python3
"""Check the Bug 3 fix (A3 stale serving row) on two replay runs.

A "repeated row" is a UE output row whose GNodeB, Throughput, Rsrp and Distance all equal
the previous row (the serving-cell data was not updated). `System Time` is not used, because
it is the ns-3 wall clock in whole seconds and repeats in normal rows.

Checks, per algorithm (ue-ideal files):
1. Number of repeated rows before and after.
2. GNodeB column identical (same handover decisions and times).
3. The rows that differ between the runs are exactly the rows that were repeated before
   (A3), or no rows at all (other algorithms).

Usage:
  python check_stale_rows.py --before <run A>/nUE-02 --after <run B>/nUE-02

Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ALGOS = ("3GPP_A3", "3GPP_REL16_CHO", "SBGH", "ideal-SBGH")
KEY_COLS = ["GNodeB", "Throughput", "Rsrp", "Distance"]
# Running totals: simulate_user does `tx_bytes_acc += tx_bytes_diff` etc. (simulator_3gpp.py:104-107),
# so one corrected row shifts every later total. They are checked separately (acc_explained).
ACC_TO_DIFF = {
    "TxPacketsAcc": "TxPacketsDiff",
    "TxBytesAcc": "TxBytesDiff",
    "RxPacketsAcc": "RxPacketsDiff",
    "RxBytesAcc": "RxBytesDiff",
}


def acc_explained(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """True if every running-total change equals the running sum of the per-step changes."""
    for acc, diff in ACC_TO_DIFF.items():
        d_acc = (b[acc] - a[acc]).fillna(0).to_numpy(float)
        d_cum = (b[diff] - a[diff]).fillna(0).cumsum().to_numpy(float)
        if not np.allclose(d_acc, d_cum, rtol=0, atol=1e-6):
            return False
    return True


def repeated_rows(df: pd.DataFrame) -> set[int]:
    k = df[KEY_COLS]
    same = (k == k.shift()).all(axis=1) & k.notna().all(axis=1)
    return set(df.index[same])


def differing_rows(a: pd.DataFrame, b: pd.DataFrame) -> set[int]:
    diff = np.zeros(len(a), dtype=bool)
    for col in a.columns:
        if col in ACC_TO_DIFF:
            continue
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            diff |= ~np.isclose(xa, ya, rtol=0, atol=1e-12, equal_nan=True)
        else:
            diff |= (x.astype(str) != y.astype(str)).to_numpy()
    return set(a.index[diff])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    args = ap.parse_args()

    ok = True
    for algo in ALGOS:
        rep_before = rep_after = 0
        decisions_same = True
        rows_match = True
        totals_explained = True
        n_diff = 0
        for f in sorted((args.before / "results" / algo / "ue-ideal").glob("UE-*.csv")):
            a = pd.read_csv(f)
            b = pd.read_csv(args.after / "results" / algo / "ue-ideal" / f.name)
            ra, rb = repeated_rows(a), repeated_rows(b)
            rep_before += len(ra)
            rep_after += len(rb)
            decisions_same &= a["GNodeB"].astype(str).equals(b["GNodeB"].astype(str))
            d = differing_rows(a, b)
            n_diff += len(d)
            expected = ra if algo == "3GPP_A3" else set()
            rows_match &= d == expected
            totals_explained &= acc_explained(a, b)
        algo_ok = decisions_same and rows_match and totals_explained and rep_after == 0
        ok &= algo_ok
        print(f"{algo:15s} repeated rows {rep_before:3d} -> {rep_after:3d} | GNodeB identical: {decisions_same} | "
              f"differing rows (excl. *Acc): {n_diff} "
              f"({'= repeated rows before' if algo == '3GPP_A3' else 'expected 0'}): "
              f"{'OK' if rows_match else 'MISMATCH'} | *Acc change = running sum of *Diff change: "
              f"{totals_explained} | {'PASS' if algo_ok else 'FAIL'}")
    print("BUG 3 CHECK", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

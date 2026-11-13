#!/usr/bin/env python3
"""Compare two replay runs file by file and report which columns changed.

Used to check the handover-penalty fix: decisions (GNodeB) must not change, and only
latency columns may change. For each UE result file it also checks that every changed
latency value sits on a handover row (GNodeB differs from the previous row) and reports
the size of the change.

Usage:
  python compare_runs.py --before <run A>/nUE-02 --after <run B>/nUE-02
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ALGOS = ("3GPP_A3", "3GPP_REL16_CHO", "SBGH", "ideal-SBGH")


def changed_columns(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    out = []
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = np.allclose(x.to_numpy(float), y.to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)
        else:
            same = x.astype(str).equals(y.astype(str))
        if not same:
            out.append(col)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    args = ap.parse_args()

    for algo in ALGOS:
        a_dir, b_dir = args.before / "results" / algo, args.after / "results" / algo
        files = sorted(p.relative_to(a_dir) for p in a_dir.rglob("*.csv"))
        cols: dict[str, set[str]] = {}
        for rel in files:
            if (a_dir / rel).stat().st_size <= 1 and (b_dir / rel).stat().st_size <= 1:
                continue  # empty in both runs (ideal-SBGH writes empty scores/UE-*.csv)
            a, b = pd.read_csv(a_dir / rel), pd.read_csv(b_dir / rel)
            assert list(a.columns) == list(b.columns) and len(a) == len(b), rel
            for c in changed_columns(a, b):
                cols.setdefault(c, set()).add(str(rel.parent))
        print(f"== {algo}: {len(files)} CSV files; changed columns: "
              + (", ".join(f"{c} (in {', '.join(sorted(d))})" for c, d in sorted(cols.items())) or "none"))

        n_ho = n_changed = n_on_ho = 0
        deltas = []
        for f in sorted((a_dir / "ue-ideal").glob("UE-*.csv")):
            a = pd.read_csv(f)
            b = pd.read_csv(b_dir / "ue-ideal" / f.name)
            assert a["GNodeB"].astype(str).equals(b["GNodeB"].astype(str)), f"GNodeB changed in {f.name}"
            g = a["GNodeB"]
            ho = (g != g.shift()) & g.shift().notna() & g.notna()
            d = (b["Latency"] - a["Latency"]).to_numpy(float)
            changed = np.abs(d) > 1e-12
            n_ho += int(ho.sum())
            n_changed += int(changed.sum())
            n_on_ho += int((changed & ho.to_numpy()).sum())
            deltas.extend(d[changed].tolist())
        rng = f"{min(deltas)*1e3:.3f}..{max(deltas)*1e3:.3f} ms" if deltas else "n/a"
        print(f"   ue-ideal: GNodeB identical; handover rows = {n_ho}; latency changed on {n_changed} rows "
              f"({n_on_ho} of them handover rows); change = {rng}")
        for score in ("scenario-score.txt",):
            sa, sb = (a_dir / score).read_text().strip(), (b_dir / score).read_text().strip()
            print(f"   {score}: {'identical' if sa == sb else f'{sa} -> {sb}'}")


if __name__ == "__main__":
    main()

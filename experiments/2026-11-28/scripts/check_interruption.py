#!/usr/bin/env python3
"""Check the interruption cost (--hoCost interruption) against the default (latency) replay run.

Expected for each algorithm's ue-ideal traces, T_int = 20 ms, rows of 100 ms:
- GNodeB (decisions) identical: A3/CHO/SBGH decide on RSRP or scores, not on the cost.
- Throughput changes only on handover rows, by the factor 1 - 0.02/0.1 = 0.8.
- Latency on handover rows: default +20 ms, interruption +2 ms -> difference -18 ms.

Usage: python check_interruption.py --default <run>/nUE-02 --interruption <run>/nUE-02 [--t-int 0.02]
Exit code 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ALGOS = ("3GPP_A3", "3GPP_REL16_CHO", "SBGH", "ideal-SBGH")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--default", type=Path, required=True)
    ap.add_argument("--interruption", type=Path, required=True)
    ap.add_argument("--t-int", type=float, default=0.02)
    ap.add_argument("--interval", type=float, default=0.1)
    args = ap.parse_args()
    c = args.t_int / args.interval
    ok = True
    for algo in ALGOS:
        n_ho = n_thr = n_bad = 0
        lat = []
        for f in sorted((args.default / "results" / algo / "ue-ideal").glob("UE-*.csv")):
            a = pd.read_csv(f)
            b = pd.read_csv(args.interruption / "results" / algo / "ue-ideal" / f.name)
            if not a["GNodeB"].astype(str).equals(b["GNodeB"].astype(str)):
                print(f"FAIL {algo} {f.name}: GNodeB differs"); ok = False; continue
            g = a["GNodeB"]
            ho = ((g != g.shift()) & g.shift().notna() & g.notna()).to_numpy()
            ta, tb = a["Throughput"].to_numpy(float), b["Throughput"].to_numpy(float)
            changed = ~np.isclose(ta, tb, rtol=1e-12, atol=0)
            n_ho += int(ho.sum()); n_thr += int(changed.sum())
            n_bad += int((changed & ~ho).sum())
            pos = ho & (ta > 0)
            if not np.allclose(tb[pos], (1 - c) * ta[pos], rtol=1e-9):
                print(f"FAIL {algo} {f.name}: handover-row throughput is not x{1 - c:.2f}"); ok = False
            lat.extend((b["Latency"] - a["Latency"]).to_numpy(float)[ho].tolist())
        lat_ok = bool(lat) and np.allclose(lat, -(0.020 - c * args.t_int / 2), atol=1e-9)
        ok &= (n_bad == 0) and (lat_ok or not lat)
        rng = f"{min(lat)*1e3:.3f}..{max(lat)*1e3:.3f} ms" if lat else "n/a"
        print(f"{algo}: decisions identical; handover rows {n_ho}; throughput changed on {n_thr} rows "
              f"({n_bad} not handover rows); handover-row latency change {rng} "
              f"(expected {-(0.020 - c * args.t_int / 2)*1e3:.3f} ms)")
        for name in ("scenario-score.txt",):
            sa = (args.default / "results" / algo / name).read_text().strip()
            sb = (args.interruption / "results" / algo / name).read_text().strip()
            print(f"   score: {sa} -> {sb}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

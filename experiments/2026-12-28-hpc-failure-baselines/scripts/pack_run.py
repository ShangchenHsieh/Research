#!/usr/bin/env python3
"""Pack the per-UE traces of one run into <algo>/series.npz, and optionally delete the large CSVs.

series.npz, arrays [UE, interval]: gnb (serving cell, -1 = none), thr_ideal and thr (Mbit/s, before and after the
gNB load model), latency_ms (after the load model; NaN if no packet arrived); and time [interval] in s.

Usage: python pack_run.py <run>/results [--delete-csv]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def read_csvs(algo_dir: Path) -> dict[str, np.ndarray]:
    ideal = sorted((algo_dir / "ue-ideal").glob("UE-*.csv"), key=lambda f: int(f.stem.split("-")[1]))
    cols: dict[str, list] = {"gnb": [], "thr_ideal": [], "thr": [], "latency_ms": []}
    time = None
    for f in ideal:
        i = pd.read_csv(f, usecols=["Time", "GNodeB", "Throughput"])
        r = pd.read_csv(algo_dir / "ue-restricted" / f.name, usecols=["Throughput", "Latency", "RxPacketsDiff"])
        if len(i) != len(r):
            raise SystemExit(f"{f}: ue-ideal has {len(i)} rows, ue-restricted {len(r)}")
        time = i["Time"].to_numpy(dtype=np.float64) if time is None else time
        cols["gnb"].append(pd.to_numeric(i["GNodeB"], errors="coerce").fillna(-1).to_numpy(dtype=np.int8))
        cols["thr_ideal"].append(i["Throughput"].to_numpy(dtype=np.float32) / 1e6)
        cols["thr"].append(r["Throughput"].to_numpy(dtype=np.float32) / 1e6)
        cols["latency_ms"].append(np.where(r["RxPacketsDiff"] > 0, r["Latency"] * 1e3, np.nan).astype(np.float32))
    if time is None:
        raise SystemExit(f"no ue-ideal/UE-*.csv in {algo_dir}")
    return {"time": time, **{k: np.stack(v) for k, v in cols.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--delete-csv", action="store_true")
    a = ap.parse_args()
    algos = [d for d in sorted(a.results.iterdir()) if (d / "ue-ideal").is_dir()]
    if not algos:
        raise SystemExit(f"no algorithm results in {a.results}")
    for d in algos:
        np.savez_compressed(d / "series.npz", **read_csvs(d))
        if a.delete_csv:
            for sub in ("ue-ideal", "ue-restricted", "gnb"):
                shutil.rmtree(d / sub, ignore_errors=True)
    print(f"[pack] {', '.join(d.name for d in algos)} in {a.results}")


if __name__ == "__main__":
    main()

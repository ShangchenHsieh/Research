#!/usr/bin/env python3
"""Copy a trace folder with the backhaul fault of Rua-Estevez et al. (OJCOMS 2026, Sec. V-B) in some cells.

Paper: the connections to two FR2 microcells drop 99-100 % of the packets, and latency rises to 10-15 times the
channel latency. Channel, signal quality and assigned bandwidth do not change. The paper's fault code is not
public. Our choices: both factors are uniform and independent per (UE, cell, 0.1 s row), with a fixed seed.

Rows with Time > fault time, in the failed cells only:
  received packets and bytes of the row x (1 - loss), rounded to whole packets; the lost ones go to LostPackets;
  LatencySum (a per-packet mean, despite its name) and LatencyLast x factor.
Rsrp, Distance, Tx* and all earlier rows keep their values. The other cells are symlinks to the source trace.
The random values do not depend on the fault time, so two fault times differ only in when the fault starts.

--cells takes FOLDER:X,Y,Z. The script stops if the Distance column does not agree with that position: in the
Zenodo trace the folder numbers do not follow scenario/sc.txt.

Usage: python make_fault_trace.py --trace <zenodo>/dataset --out <dir> --fault-time 300 \
         --cells 2:200,50,3 3:200,-50,3 [--loss 0.99 1.0] [--latency 10 15] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

POSITION_TOLERANCE_M = 0.1


def parse_cell(text: str) -> tuple[int, tuple[float, float, float]]:
    cell, pos = text.split(":")
    x, y, z = (float(v) for v in pos.split(","))
    return int(cell), (x, y, z)


def check_position(df: pd.DataFrame, pos: tuple[float, float, float]) -> float:
    """Largest difference (m) between Distance and the distance UE - pos, on about 100 rows spread over the trace."""
    d = df.iloc[::max(1, len(df) // 100)]
    ue = np.array([[float(v) for v in p.split(":")] for p in d["UE Position"]])
    return float(np.abs(np.linalg.norm(ue - np.array(pos), axis=1) - d["Distance"].to_numpy()).max())


def apply_fault(df: pd.DataFrame, fault_time: float, loss: tuple[float, float], latency: tuple[float, float],
                rng: np.random.Generator) -> pd.DataFrame:
    """The faulted copy of one (UE, cell) trace. The input is not changed."""
    out = df.copy()
    p = rng.uniform(*loss, len(df))
    f = rng.uniform(*latency, len(df))
    bad = df["Time"].to_numpy() > fault_time + 1e-6
    d_pkt = np.diff(df["RxPackets"].to_numpy(dtype=np.int64), prepend=0)
    d_byt = np.diff(df["RxBytes"].to_numpy(dtype=np.int64), prepend=0)
    keep = np.where(bad, np.rint(d_pkt * (1 - p)), d_pkt).astype(np.int64)
    size = np.divide(d_byt, d_pkt, out=np.zeros(len(df)), where=d_pkt > 0)
    byt = np.where(bad, np.rint(keep * size), d_byt).astype(np.int64)
    out["RxPackets"] = np.cumsum(keep)
    out["RxBytes"] = np.cumsum(byt)
    out["LostPackets"] = df["LostPackets"] + np.cumsum(d_pkt - keep)
    for c in ("LatencySum", "LatencyLast"):
        out[c] = np.where(bad, df[c] * f, df[c])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fault-time", type=float, required=True, help="s; 0 = from the start")
    ap.add_argument("--cells", nargs="+", type=parse_cell, required=True)
    ap.add_argument("--loss", nargs=2, type=float, default=(0.99, 1.0))
    ap.add_argument("--latency", nargs=2, type=float, default=(10.0, 15.0))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    trace, out = a.trace.resolve(), a.out.resolve()
    if out == trace or trace in out.parents or out in trace.parents:
        sys.exit(f"--out must not be, contain or lie inside the source trace {trace}")
    meta = {"source": str(trace), "fault_time_s": a.fault_time, "cells": {str(c): p for c, p in a.cells},
            "loss": list(a.loss), "latency_factor": list(a.latency), "seed": a.seed}
    meta = json.loads(json.dumps(meta))
    if out.exists():
        done = out / "fault.json"
        if done.is_file() and json.loads(done.read_text()) == meta:
            print(f"[fault] {out} exists with the same settings; nothing to do")
            return
        sys.exit(f"{out} exists with other settings; choose another folder or remove it")

    params = json.loads((trace / "parameters.json").read_text())
    cells = dict(a.cells)
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    ues = sorted(int(p.name) for p in trace.iterdir() if p.name.isdigit())
    for ue in ues:
        (tmp / str(ue)).mkdir(parents=True)
        for src in sorted((trace / str(ue)).iterdir()):
            if not src.name.isdigit():
                continue
            cell, dst = int(src.name), tmp / str(ue) / src.name
            if cell not in cells:
                dst.symlink_to(src.resolve(), target_is_directory=True)
                continue
            df = pd.read_csv(src / "traces.csv")
            err = check_position(df, cells[cell])
            if err > POSITION_TOLERANCE_M:
                sys.exit(f"UE {ue}, cell folder {cell} is not at {cells[cell]} (distance differs by {err:.1f} m)")
            dst.mkdir()
            rng = np.random.default_rng([a.seed, ue, cell])
            apply_fault(df, a.fault_time, tuple(a.loss), tuple(a.latency), rng).to_csv(dst / "traces.csv", index=False)
    (tmp / "parameters.json").write_text(json.dumps(params, indent=4) + "\n")
    (tmp / "fault.json").write_text(json.dumps(meta, indent=2) + "\n")
    tmp.rename(out)
    print(f"[fault] {len(ues)} UEs, cells {sorted(cells)} fail at {a.fault_time:g} s -> {out}")


if __name__ == "__main__":
    main()

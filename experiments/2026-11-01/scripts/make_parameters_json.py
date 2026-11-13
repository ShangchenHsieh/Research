#!/usr/bin/env python3
"""Rebuild the parameters.json that `main.py --trace` needs, for the Zenodo HetNet traces.

The dataset was generated with `python3 main.py --simTime 1000 --nUEs 20` (dataset README), but the
parameters.json that main.py writes was not kept. This script rebuilds it:
- values that the traces determine are derived from all traces and checked for consistency;
- the other values are what main.py (ed7d43c) writes for that command: its defaults, with the same types.

It also writes a provenance table (--provenance) with the source of every value. It reads the traces only.

Usage: python make_parameters_json.py --dataset <zenodo>/dataset --out <zenodo>/dataset/parameters.json \
           --provenance experiments/2026-11-01/dataset-parameters.provenance.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_GNBS = 8
UDP_IP_HEADER_BYTES = 28  # 8 B UDP + 20 B IPv4: ns-3 FlowMonitor counts IP-level bytes
GENERATION_COMMAND = "python3 main.py --simTime 1000 --nUEs 20"


def derive(dataset: Path) -> tuple[dict, dict]:
    """Derive trace-determined values. Raises ValueError on any inconsistency."""
    ues = sorted(int(p.name) for p in dataset.iterdir() if p.is_dir() and p.name.isdigit())
    if ues != list(range(len(ues))):
        raise ValueError(f"UE folders are not 0..N-1: {ues}")
    ref_time = None
    pkt_bytes, pkts_per_s, last_tx_step = set(), [], []
    for ue in ues:
        for g in range(N_GNBS):
            f = dataset / str(ue) / str(g) / "traces.csv"
            if not f.is_file():
                raise ValueError(f"missing {f}")
            d = pd.read_csv(f, usecols=["Time", "TxPackets", "TxBytes"])
            t = d["Time"].to_numpy()
            if ref_time is None:
                ref_time = t
            elif len(t) != len(ref_time) or not np.array_equal(t, ref_time):
                raise ValueError(f"Time grid of {f} differs from UE 0 / gNB 0")
            tx, tb = d["TxPackets"].to_numpy(), d["TxBytes"].to_numpy()
            pkt_bytes.update(np.unique(np.round(tb[tx > 0] / tx[tx > 0], 6)).tolist())
            steps = np.diff(tx)
            pkts_per_s.append(np.median(steps) / np.median(np.diff(t)))
            last_tx_step.append(steps[-1])
    step = np.unique(np.round(np.diff(ref_time), 9))
    if len(step) != 1:
        raise ValueError(f"Time step is not constant: {step}")
    if len(pkt_bytes) != 1:
        raise ValueError(f"bytes per packet differ between traces: {sorted(pkt_bytes)}")
    rate = np.unique(np.round(pkts_per_s, 6))
    if len(rate) != 1:
        raise ValueError(f"median packet rate differs between traces: {rate}")
    if min(last_tx_step) <= 0:
        raise ValueError("some trace stops transmitting before the end (MaxPackets > 0?)")
    payload = int(round(pkt_bytes.pop())) - UDP_IP_HEADER_BYTES
    derived = {
        "nUEs": len(ues),
        "simTime": float(ref_time[-1]),
        "interval": float(step[0]),
        "packetSize": payload,
        "bitRate": float(rate[0] * payload * 8),
        "max_packets": 0,
    }
    evidence = {
        "nUEs": f"{len(ues)} UE folders, each with {N_GNBS} gNB traces",
        "simTime": f"last Time = {ref_time[-1]} s; all {len(ues) * N_GNBS} traces share one {len(ref_time)}-row Time grid",
        "interval": f"constant Time step {step[0]} s",
        "packetSize": f"TxBytes/TxPackets = {payload + UDP_IP_HEADER_BYTES} B in every trace, minus {UDP_IP_HEADER_BYTES} B UDP/IPv4 header",
        "bitRate": f"median {rate[0]:.0f} packets/s in every trace x {payload} B x 8",
        "max_packets": "every trace still transmits in its last interval (unlimited)",
    }
    return derived, evidence


def build(dataset: Path) -> tuple[dict, dict]:
    derived, evidence = derive(dataset)
    # main.py (ed7d43c) defaults for the generation command, with main.py's types.
    defaults = {
        "debug": False, "seed": 1234, "errorModel": "ns3::NrEesmCcT1", "tolerance": 1,
        "Hys": 5, "NrMeasureInt": 0.1, "A3Offset": 3, "timeToTrigger": 0.1,
        "speed": 10.0, "trayectoryTime": 5.0,
    }
    # main.py's own expected values for the derived keys; a mismatch means the README command is wrong.
    expected = {"nUEs": 20, "simTime": 1000.0, "interval": 0.1, "packetSize": 1000,
                "bitRate": 380000000.0, "max_packets": 0}
    for k, v in expected.items():
        if derived[k] != v:
            raise ValueError(f"{k}: traces give {derived[k]!r}, '{GENERATION_COMMAND}' implies {v!r}")
    order = ["debug", "simTime", "max_packets", "seed", "nUEs", "interval", "errorModel", "tolerance",
             "Hys", "NrMeasureInt", "A3Offset", "packetSize", "bitRate", "timeToTrigger", "speed",
             "trayectoryTime"]  # the order main.py writes
    values = {**defaults, **derived}
    params = {k: values[k] for k in order}
    source = {k: f"derived from traces: {evidence[k]}" for k in derived}
    source["seed"] = "main.py default; per-UE ns-3 seed is 1234 + ue (dataset README; trajectories replayed exactly on 2026-10-19)"
    source["errorModel"] = "main.py default; dataset README provenance table"
    source["tolerance"] = "main.py default; dataset README provenance table"
    for k in ("speed", "trayectoryTime"):
        source[k] = "main.py default; unused by ns-3 when a waypoints file is given (dataset README)"
    for k in ("Hys", "NrMeasureInt", "A3Offset", "timeToTrigger"):
        source[k] = "main.py default; Python replay only, not recoverable from traces. NOTE: in --trace mode main.py reads Hys, A3Offset, NrMeasureInt from this file, not from the CLI"
    source["debug"] = "main.py default (--logging 0)"
    return params, source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--provenance", type=Path, required=True, help="Markdown table of value sources")
    args = ap.parse_args()
    params, source = build(args.dataset)
    args.out.write_text(json.dumps(params, indent=4) + "\n")
    lines = [f"# Provenance of {args.out.name}", "",
             f"Rebuilt by `experiments/2026-11-01/scripts/make_parameters_json.py` for `{GENERATION_COMMAND}`.", "",
             "| Key | Value | Source |", "|---|---|---|"]
    lines += [f"| `{k}` | `{json.dumps(v)}` | {source[k]} |" for k, v in params.items()]
    args.provenance.write_text("\n".join(lines) + "\n")
    print(json.dumps(params, indent=4))


if __name__ == "__main__":
    main()

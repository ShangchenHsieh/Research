"""Operational handover metrics for every algorithm: handover rate, ping-pong rate, dwell time.

Definitions (as in the 2026-11-28 issue list, issue 7):
- Handover: the serving gNB (GNodeB column) changes between two rows. Rows without a serving
  gNB (NaN, or -1 in the DDQN traces) are dropped first, so the first attach is not a handover.
- Ping-pong: A -> B -> A with a stay on B shorter than `pp_window` seconds.
- Dwell time: time on one gNB between two handovers (the first and last stays are excluded).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PP_WINDOW_S = 1.0


def handover_stats(gnodeb, interval: float, pp_window: float = PP_WINDOW_S) -> dict:
    """Handover statistics of one UE from its per-row serving gNB."""
    g = pd.to_numeric(pd.Series(list(gnodeb)), errors="coerce")
    g = g[g.notna() & (g != -1)].to_numpy()
    runs = []  # [gNB, rows]
    for cell in g:
        if runs and runs[-1][0] == cell:
            runs[-1][1] += 1
        else:
            runs.append([cell, 1])
    stays = [(cell, n * interval) for cell, n in runs]
    pingpongs = sum(1 for k in range(1, len(stays) - 1)
                    if stays[k - 1][0] == stays[k + 1][0] and stays[k][1] < pp_window - 1e-9)
    return {
        "handovers": max(len(stays) - 1, 0),
        "pingpongs": pingpongs,
        "dwell_s": [d for _, d in stays[1:-1]],
        "duration_s": len(gnodeb) * interval,
    }


def _row(algorithm: str, ue: str, handovers: int, pingpongs: int, dwell: list, duration: float) -> dict:
    return {
        "algorithm": algorithm, "ue": ue, "duration_s": duration, "handovers": handovers,
        "handovers_per_ue_per_min": handovers / duration * 60 if duration else float("nan"),
        "pingpongs": pingpongs, "pingpong_share": pingpongs / handovers if handovers else 0.0,
        "dwell_median_s": float(np.median(dwell)) if dwell else float("nan"),
        "dwell_p10_s": float(np.quantile(dwell, 0.1)) if dwell else float("nan"),
    }


def write_handover_metrics(results_dir, interval: float, pp_window: float = PP_WINDOW_S) -> Path:
    """Read <results_dir>/<ALGO>/ue-ideal/UE-*.csv and write <results_dir>/handover-metrics.csv
    with one row per UE and one row (ue = "all") per algorithm. Returns the written path."""
    results_dir = Path(results_dir)
    rows = []
    for algo_dir in sorted(p for p in results_dir.iterdir() if (p / "ue-ideal").is_dir()):
        files = sorted((algo_dir / "ue-ideal").glob("UE-*.csv"), key=lambda f: int(f.stem.split("-")[1]))
        tot_ho = tot_pp = 0
        tot_dur = 0.0
        tot_dwell: list = []
        for f in files:
            s = handover_stats(pd.read_csv(f, usecols=["GNodeB"])["GNodeB"], interval, pp_window)
            rows.append(_row(algo_dir.name, f.stem, s["handovers"], s["pingpongs"], s["dwell_s"], s["duration_s"]))
            tot_ho += s["handovers"]
            tot_pp += s["pingpongs"]
            tot_dur += s["duration_s"]
            tot_dwell += s["dwell_s"]
        if files:
            rows.append(_row(algo_dir.name, "all", tot_ho, tot_pp, tot_dwell, tot_dur))
    out = results_dir / "handover-metrics.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out

"""Metrics of one run around a cell failure. Input: the arrays of series.npz (see pack_run.py).

Throughput is after the gNB load model. "After the failure" means Time > fault time (row 300.1 covers 300.0-300.1 s).

- data_30s_mb: data received per phone in the 30 s after the failure (MB).
- affected phones: served by a failed cell in the last row before the failure.
- leave_s: time from the failure to an affected phone's first row on a working cell (inf = never).
- recover_s: start of the first 1 s window, fully after the failure, in which an affected phone's mean throughput is
  at least 90 % of its mean in the 10 s before the failure (inf = never). Resolution 0.1 s.
- on_failed: share of phone-time on a failed cell.
- entries: moves from a working cell (or no cell) into a failed cell, per phone per minute.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


LATE_BY_ONE_ROW = ("3GPP_A3", "3GPP_REL16_CHO")


def align_rows(s: dict, algo: str) -> dict:
    """A3 and CHO (simulator_3gpp.py, simulator_3gpp_rel16.py) write the cell and the data of row i into row i + 1.
    SBGH and the DDQN write them into row i. Move the A3 and CHO rows back by one; the last row is repeated."""
    if algo not in LATE_BY_ONE_ROW:
        return s
    return {k: v if k == "time" else np.concatenate([v[:, 1:], v[:, -1:]], axis=1) for k, v in s.items()}


def forward_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean of x[..., k : k + w] for each k with a complete window."""
    c = np.cumsum(np.concatenate([np.zeros((*x.shape[:-1], 1)), x], axis=-1), axis=-1, dtype=np.float64)
    return (c[..., w:] - c[..., :-w]) / w


def first_true(mask: np.ndarray) -> float:
    k = np.flatnonzero(mask)
    return float(k[0]) if len(k) else np.inf


def median(x) -> float:
    """Median that keeps inf (never) as a value."""
    x = np.sort(np.asarray(x, dtype=float))
    if not len(x):
        return np.nan
    a, b = x[(len(x) - 1) // 2], x[len(x) // 2]
    return float(a) if a == b else float((a + b) / 2)


def run_metrics(s: dict, failed: list[int], fault_time: float | None, interval: float = 0.1,
                window_s: float = 30.0, pre_s: float = 10.0, level: float = 0.9, hold_s: float = 1.0) -> dict:
    """fault_time None: no failure. The failure metrics are NaN if they do not apply."""
    thr, gnb, t = s["thr"], s["gnb"], s["time"]
    m = {"agg_thr_mbps": float(thr.sum(axis=0).mean()),
         "worst_ue_mbps": float(thr.mean(axis=1).min()),
         "latency_ms": float(np.nanmean(s["latency_ms"]))}
    if fault_time is None:
        return m
    after = t > fault_time + EPS
    k0 = int(np.argmax(after))
    w = round(window_s / interval)
    bad = np.isin(gnb, failed)
    m["agg_thr_after_mbps"] = float(thr[:, k0:].sum(axis=0).mean())
    m["data_30s_mb"] = float(thr[:, k0:k0 + w].sum(axis=1).mean() * interval / 8)
    m["on_failed_30s"] = float(bad[:, k0:k0 + w].mean())
    m["on_failed_after"] = float(bad[:, k0:].mean())
    prev = np.concatenate([bad[:, :1] if k0 == 0 else bad[:, k0 - 1:k0], bad[:, k0:-1]], axis=1)
    minutes = bad[:, k0:].size * interval / 60
    m["entries_per_ue_min"] = float((bad[:, k0:] & ~prev).sum() / minutes)
    if k0 == 0:
        return m  # failure from the start: there is no earlier level
    aff = np.flatnonzero(bad[:, k0 - 1])
    m["affected"] = len(aff)
    pre = thr[:, max(0, k0 - round(pre_s / interval)):k0].mean(axis=1)
    m["pre_thr_mbps"] = float(pre.mean())
    leave, recover = [], []
    for u in aff:
        leave.append(first_true(~bad[u, k0:]) * interval)
        if pre[u] > 0:
            recover.append(first_true(forward_mean(thr[u, k0:], round(hold_s / interval)) >= level * pre[u]) * interval)
    if len(aff):
        m["data_30s_affected_mb"] = float(thr[aff, k0:k0 + w].sum(axis=1).mean() * interval / 8)
        m["pre_30s_affected_mb"] = float(pre[aff].mean() * window_s / 8)
        m["leave_median_s"] = median(leave)
        m["left_30s_share"] = float(np.mean(np.array(leave) <= window_s))
        m["recover_median_s"] = median(recover)
        m["recovered_30s_share"] = float(np.mean(np.array(recover) <= window_s)) if recover else np.nan
    return m


def time_to_pass(thr: np.ndarray, ref: np.ndarray, t: np.ndarray, fault_time: float, interval: float = 0.1,
                 smooth_s: float = 30.0) -> float:
    """Time from the failure to the start of the first 30 s window in which the aggregate mean throughput of `thr`
    reaches that of `ref` (arrays [UE, interval])."""
    k0 = int(np.argmax(t > fault_time + EPS))
    w = round(smooth_s / interval)
    a, b = (forward_mean(x[:, k0:].sum(axis=0), w) for x in (thr, ref))
    return first_true(a >= b) * interval

"""Unit tests of the failure model and of the failure metrics (synthetic data, a few seconds)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from failure_metrics import align_rows, run_metrics, time_to_pass
from make_fault_trace import apply_fault

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/make_fault_trace.py"


def trace(rows=100, cell=(200, 50, 3), gap=()):
    t = np.round(np.arange(1, rows + 1) * 0.1, 1)
    pkt = np.full(rows, 4000)
    pkt[list(gap)] = 0
    y = -200 + t
    return pd.DataFrame({"Time": t, "TxPackets": np.cumsum(np.full(rows, 4750)), "RxBytes": np.cumsum(pkt * 1028),
                         "RxPackets": np.cumsum(pkt), "LatencySum": 0.02, "LatencyLast": 0.018, "LostPackets": 0,
                         "Distance": np.sqrt((200 - cell[0]) ** 2 + (y - cell[1]) ** 2 + (1.5 - cell[2]) ** 2),
                         "Rsrp": -80.0, "UE Position": [f"200:{v}:1.5" for v in y]})


def test_fault_changes_only_rows_after_the_fault_time():
    df = trace(gap=(80,))
    out = apply_fault(df, 5.0, (0.99, 1.0), (10, 15), np.random.default_rng(0))
    pd.testing.assert_frame_equal(out.iloc[:50], df.iloc[:50], check_dtype=False)
    d, d0 = np.diff(out["RxPackets"], prepend=0), np.diff(df["RxPackets"], prepend=0)
    assert (d[50:] <= 0.01 * d0[50:] + 0.5).all() and (d >= 0).all() and d[50:].sum() > 0
    assert np.allclose(np.diff(out["RxBytes"], prepend=0), d * 1028)
    lost = np.diff(out["LostPackets"], prepend=0)
    assert (lost + d == d0).all()
    f = out["LatencySum"][50:] / 0.02
    assert f.min() >= 10 and f.max() <= 15
    for c in ("Rsrp", "Distance", "TxPackets", "Time"):
        assert (out[c] == df[c]).all()


def test_random_values_do_not_depend_on_the_fault_time():
    df = trace()
    a, b = (apply_fault(df, t, (0.99, 1.0), (10, 15), np.random.default_rng(1)) for t in (0.0, 5.0))
    assert np.allclose(a["LatencySum"][50:], b["LatencySum"][50:])


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "src"
    for ue in range(2):
        for cell, pos in ((1, (0, -50, 3)), (2, (200, 50, 3))):
            (src / str(ue) / str(cell)).mkdir(parents=True)
            trace(cell=pos).to_csv(src / str(ue) / str(cell) / "traces.csv", index=False)
    (src / "parameters.json").write_text(json.dumps({"nUEs": 2}))
    return src


def run(src, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--trace", str(src), "--out", str(out), "--fault-time", "5", *extra],
                          capture_output=True, text=True)


def test_folder_links_healthy_cells_and_refuses_changed_settings(source, tmp_path):
    out = tmp_path / "f"
    before = (source / "0/2/traces.csv").read_bytes()
    assert run(source, out, "--cells", "2:200,50,3").returncode == 0
    assert (out / "0/1").is_symlink() and not (out / "0/2").is_symlink()
    assert (source / "0/2/traces.csv").read_bytes() == before
    assert "nothing to do" in run(source, out, "--cells", "2:200,50,3").stdout
    assert run(source, out, "--cells", "2:200,50,3", "--seed", "1").returncode != 0
    assert run(source, source / "x", "--cells", "2:200,50,3").returncode != 0


def test_wrong_cell_position_is_refused(source, tmp_path):
    r = run(source, tmp_path / "f", "--cells", "1:200,50,3")
    assert r.returncode != 0 and "is not at" in r.stderr and not (tmp_path / "f").exists()


def series(rows=1000):
    """Phone 0: cell 2, leaves 2 s after the failure at 50 s and recovers. Phone 1: cell 2, stays. Phone 2: cell 0."""
    t = np.round(np.arange(1, rows + 1) * 0.1, 1)
    gnb = np.array([np.full(rows, 2), np.full(rows, 2), np.zeros(rows)], dtype=int)
    thr = np.full((3, rows), 100.0)
    gnb[0, 520:] = 1
    thr[0, 500:520] = 0
    thr[1, 500:] = 0
    return {"time": t, "gnb": gnb, "thr": thr, "latency_ms": np.full((3, rows), 20.0)}


def test_delayed_failure_metrics():
    m = run_metrics(series(), [2, 3], 50.0)
    assert m["affected"] == 2
    assert m["left_30s_share"] == 0.5 and m["recovered_30s_share"] == 0.5
    assert np.isinf(m["leave_median_s"]) and np.isinf(m["recover_median_s"])
    assert m["data_30s_mb"] == pytest.approx((28 + 0 + 30) * 100 / 8 / 3)
    assert m["data_30s_affected_mb"] == pytest.approx(28 * 100 / 8 / 2)
    assert m["on_failed_30s"] == pytest.approx((2 + 30) / 90)
    assert m["entries_per_ue_min"] == 0
    s = series()
    one = run_metrics({k: (v if k == "time" else v[:1]) for k, v in s.items()}, [2, 3], 50.0)
    assert one["leave_median_s"] == pytest.approx(2.0)
    assert one["recover_median_s"] == pytest.approx(1.9)  # 9 of the 10 rows of this 1 s window are at full rate


def test_failure_from_the_start_and_no_failure():
    m = run_metrics(series(), [2], 0.0)
    assert "affected" not in m and m["on_failed_after"] == pytest.approx((520 + 1000) / 3000)
    assert "data_30s_mb" not in run_metrics(series(), [2], None)


def test_entries_count_moves_into_failed_cells():
    s = series()
    s["gnb"][2, 600:610] = 3
    assert run_metrics(s, [2, 3], 50.0)["entries_per_ue_min"] == pytest.approx(1 / (3 * 50 / 60))


def test_time_to_pass():
    t = np.round(np.arange(1, 2001) * 0.1, 1)
    ref, x = np.full((1, 2000), 10.0), np.zeros((1, 2000))
    x[0, 1000:] = 20.0
    assert time_to_pass(x, ref, t, 50.0) == pytest.approx(35.0)  # 15 s at 0 and 15 s at 20 Mbit/s
    assert np.isinf(time_to_pass(np.zeros((1, 2000)), ref, t, 50.0))


def test_a3_and_cho_rows_move_back_by_one():
    s = {"time": np.arange(4.0), "gnb": np.array([[-1, 2, 2, 5]]), "thr": np.array([[0.0, 7, 8, 9]])}
    a = align_rows(s, "3GPP_A3")
    assert a["gnb"].tolist() == [[2, 2, 5, 5]] and a["thr"].tolist() == [[7, 8, 9, 9]] and (a["time"] == s["time"]).all()
    assert align_rows(s, "SBGH") is s

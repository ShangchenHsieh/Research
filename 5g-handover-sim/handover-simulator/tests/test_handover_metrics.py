"""Handover count, ping-pong and dwell time from the ue-ideal traces of every algorithm."""
import math

import pandas as pd
import pytest

from handover_metrics import handover_stats, write_handover_metrics

NAN = float("nan")


def test_first_attach_is_not_a_handover():
    s = handover_stats([NAN, NAN, 4, 4, 4], interval=0.1)
    assert s["handovers"] == 0 and s["pingpongs"] == 0


def test_counts_handovers_pingpongs_and_dwell():
    # 0 0 0 | 1 | 0 0 0 0 0 0 0 0 0 0 0 0 | 2 2   (0.1 s rows)
    g = [0] * 3 + [1] + [0] * 12 + [2] * 2
    s = handover_stats(g, interval=0.1, pp_window=1.0)
    assert s["handovers"] == 3
    assert s["pingpongs"] == 1             # 0 -> 1 -> 0 with 0.1 s on gNB 1
    assert s["dwell_s"] == pytest.approx([0.1, 1.2])  # stays between two handovers
    assert s["duration_s"] == pytest.approx(1.8)


def test_long_stay_is_not_a_pingpong():
    g = [0] * 3 + [1] * 10 + [0] * 3       # 1.0 s on gNB 1 is not < 1 s
    assert handover_stats(g, interval=0.1, pp_window=1.0)["pingpongs"] == 0


def test_no_cell_marker_minus_one_is_ignored():
    assert handover_stats([-1, -1, 3, 3, 5], interval=0.1)["handovers"] == 1


def test_write_handover_metrics(tmp_path):
    for algo, ues in {"3GPP_A3": [[NAN, 1, 1, 2, 2]], "DDQN": [[0, 1, 0, 1, 0], [3, 3, 3, 3, 3]]}.items():
        d = tmp_path / algo / "ue-ideal"
        d.mkdir(parents=True)
        for k, g in enumerate(ues):
            pd.DataFrame({"Time": [0.1 * (i + 1) for i in range(len(g))], "GNodeB": g}).to_csv(d / f"UE-{k}.csv", index=False)
    out = write_handover_metrics(tmp_path, interval=0.1)
    df = pd.read_csv(out)
    total = df[df["ue"] == "all"].set_index("algorithm")
    assert total.loc["3GPP_A3", "handovers"] == 1
    assert total.loc["DDQN", "handovers"] == 4
    assert total.loc["DDQN", "pingpongs"] == 3
    assert total.loc["DDQN", "handovers_per_ue_per_min"] == pytest.approx(4 / 1.0 * 60)
    assert len(df[df["algorithm"] == "DDQN"]) == 3  # 2 UEs + total
    assert math.isnan(total.loc["3GPP_A3", "dwell_median_s"])  # no stay between two handovers

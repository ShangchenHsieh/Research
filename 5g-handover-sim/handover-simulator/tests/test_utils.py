import os

import pandas as pd
import pytest

import utils


def test_get_datarate():
    assert utils.get_datarate(20.0e6) == pytest.approx(80.0e6)


def test_get_datarate_zero_bandwidth():
    assert utils.get_datarate(0.0) == 0.0


def test_apply_penalty_full_time_applies_full_penalty():
    # Real call sites (simulator_3gpp.py, simulator_3gpp_rel16.py, simulator_sbgh.py) always
    # pass a single-row Series (from `.iloc[index]`) as connected_gnb.
    connected_gnb = pd.Series({"Latency": 0.010, "Throughput": 100.0})
    penalty_dict = {"Latency": 0.020}
    result = utils.apply_penalty(connected_gnb, penalty_dict, time=1.0, interval=0.5)
    assert result["Latency"] == pytest.approx(0.030)


def test_apply_penalty_partial_time_scales_penalty():
    connected_gnb = pd.Series({"Latency": 0.010})
    penalty_dict = {"Latency": 0.020}
    # time < interval -> penalty scaled by time/interval
    result = utils.apply_penalty(connected_gnb, penalty_dict, time=0.25, interval=0.5)
    assert result["Latency"] == pytest.approx(0.010 + 0.020 * 0.5)


def test_apply_penalty_latency_key_targets_latencysum_column_of_trace_row():
    # Trace rows from load_dataframes() have "LatencySum", not "Latency", while main.py
    # uses penalty_dict = {"Latency": 0.020}. The penalty must reach "LatencySum".
    connected_gnb = pd.Series({"LatencySum": 0.010, "Throughput": 100.0, "UE Position": "(0,0)"})
    result = utils.apply_penalty(connected_gnb, {"Latency": 0.020}, time=1.0, interval=0.5)
    assert result["LatencySum"] == pytest.approx(0.030)
    assert "Latency" not in result
    assert result["Throughput"] == pytest.approx(100.0)


def test_apply_penalty_raises_when_key_matches_no_column():
    # A penalty that matches no column must not be skipped without notice.
    connected_gnb = pd.Series({"LatencySum": 0.010})
    with pytest.raises(KeyError):
        utils.apply_penalty(connected_gnb, {"Jitter": 0.005}, time=1.0, interval=0.5)


def test_apply_penalty_none_connected_gnb_returns_none():
    assert utils.apply_penalty(None, {"Latency": 0.02}, time=1.0, interval=0.5) is None


def test_apply_penalty_none_penalty_dict_returns_input_unchanged():
    connected_gnb = pd.Series({"Latency": 0.010})
    result = utils.apply_penalty(connected_gnb, None, time=1.0, interval=0.5)
    assert result["Latency"] == pytest.approx(0.010)


def test_get_gnb_data():
    df0 = pd.DataFrame({"Rsrp": [-90, -85]})
    df1 = pd.DataFrame({"Rsrp": [-70, -65]})
    dataframes = [df0, df1]
    row = utils.get_gnb_data(1, dataframes, 0)
    assert row["Rsrp"] == -70


@pytest.mark.parametrize(
    "value, expected",
    [
        (500, "500.00 Hz"),
        (1500, "1.50 kHz"),
        (2_500_000, "2.50 MHz"),
        (3_500_000_000, "3.50 GHz"),
    ],
)
def test_format_frequency_numeric(value, expected):
    assert utils.format_frequency(value) == expected


def test_format_frequency_non_numeric():
    assert utils.format_frequency("not-a-number") == "Invalid input. Please provide a numeric value."


def test_parse_scenario_file(tmp_path):
    scenario_file = tmp_path / "scenario.txt"
    scenario_file.write_text(
        "# comment line, should be ignored\n"
        "\n"
        "!0.0 1000.0 0.0 1000.0\n"
        "*0 2000000000 5000000 20000000\n"
        "0 100.0 200.0 10.0 0 30.0 macro\n"
    )

    scenario_info = utils.parse_scenario_file(str(scenario_file))

    assert scenario_info["scenario_dimensions"] == {
        "min_x": 0.0,
        "max_x": 1000.0,
        "min_y": 0.0,
        "max_y": 1000.0,
    }
    assert scenario_info["bands"] == [
        {
            "Band_ID": 0,
            "Central_Frequency_Hz": 2000000000.0,
            "User_Bandwidth_Hz": 5000000.0,
            "GNB_Bandwidth_Hz": 20000000.0,
        }
    ]
    assert scenario_info["gnbs"] == [
        {
            "GNB_ID": 0,
            "Position_X": "100.0",
            "Position_Y": "200.0",
            "Position_Z": "10.0",
            "Band_ID": 0,
            "Transmission_Power_dBm": "30.0",
            "Type": "macro",
        }
    ]


def test_load_dataframes(tmp_path):
    for ue in range(2):
        for gnb in range(2):
            folder = tmp_path / str(ue) / str(gnb)
            folder.mkdir(parents=True)
            pd.DataFrame({"Rsrp": [ue * 10 + gnb]}).to_csv(folder / "traces.csv", index=False)

    dataframes = utils.load_dataframes(str(tmp_path), nUEs=2, nGnb=2)

    assert len(dataframes) == 2
    assert len(dataframes[0]) == 2
    assert dataframes[1][1]["Rsrp"].iloc[0] == 11


def test_load_dataframes_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        utils.load_dataframes(str(tmp_path), nUEs=1, nGnb=1)


# ---- Handover interruption cost (issues 4-6, 2026-11-28) ----

def trace_row():
    return pd.Series({"Throughput": 100e6, "RxBytesDiff": 1.25e6, "RxPacketsDiff": 1250.0,
                      "TxBytesDiff": 1.3e6, "TxPacketsDiff": 1300.0, "LatencySum": 0.010,
                      "UE Position": "0:0:1.5"})


def test_interruption_removes_the_gap_share_of_the_row_data():
    # T_int = 20 ms in a 100 ms row: 20 % of the row's data is not received.
    row = utils.apply_penalty(trace_row(), {"Interruption": 1.0}, time=0.02, interval=0.1)
    assert row["Throughput"] == pytest.approx(80e6)
    assert row["RxBytesDiff"] == pytest.approx(1.0e6)
    assert row["RxPacketsDiff"] == pytest.approx(1000.0)
    assert row["TxBytesDiff"] == pytest.approx(1.3e6)  # the server still sends
    assert row["TxPacketsDiff"] == pytest.approx(1300.0)


def test_interruption_adds_the_wait_of_the_buffered_packets_to_the_row_mean_latency():
    # 20 % of the packets arrive in the 20 ms gap and wait 10 ms on average: +2 ms on the row mean.
    row = utils.apply_penalty(trace_row(), {"Interruption": 1.0}, time=0.02, interval=0.1)
    assert row["LatencySum"] == pytest.approx(0.010 + 0.2 * 0.010)


def test_interruption_longer_than_the_row_removes_all_row_data():
    row = utils.apply_penalty(trace_row(), {"Interruption": 1.0}, time=0.15, interval=0.1)
    assert row["Throughput"] == 0 and row["RxBytesDiff"] == 0 and row["RxPacketsDiff"] == 0


def test_interruption_needs_a_throughput_column():
    with pytest.raises(KeyError):
        utils.apply_penalty(pd.Series({"LatencySum": 0.01}), {"Interruption": 1.0}, time=0.02, interval=0.1)


@pytest.mark.parametrize("cost, t_int, ho_interval, expected", [
    ("latency", 0.020, 0.1, ({"Latency": 0.020}, 0.1)),        # released model (main.py)
    ("interruption", 0.020, 0.1, ({"Interruption": 1.0}, 0.020)),
    ("interruption", 0.0, 0.1, ({"Interruption": 1.0}, 0.0)),  # no cost
])
def test_handover_penalty_builds_dict_and_timer(cost, t_int, ho_interval, expected):
    assert utils.handover_penalty(cost, t_int, ho_interval) == expected


def test_handover_penalty_rejects_unknown_model():
    with pytest.raises(ValueError):
        utils.handover_penalty("free", 0.02, 0.1)

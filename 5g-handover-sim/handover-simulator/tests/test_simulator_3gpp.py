import pandas as pd
import pytest

import simulator_3gpp


def make_gnb_trace(times, rsrp_values, throughput=10.0e6):
    return pd.DataFrame({
        "Time": times,
        "Rsrp": rsrp_values,
        "Throughput": [throughput] * len(times),
        "TxPacketsDiff": [1] * len(times),
        "TxBytesDiff": [100] * len(times),
        "RxPacketsDiff": [1] * len(times),
        "RxBytesDiff": [100] * len(times),
        "LatencySum": [0.01] * len(times),
        "JitterSum": [0.001] * len(times),
        "LostPacketsDiff": [0] * len(times),
        "Distance": [50.0] * len(times),
        "UE Position": ["(0,0)"] * len(times),
        "System Time": times,
    })


def test_simulate_user_first_interval_has_no_connection_yet():
    # The connection decision made during interval N only takes effect in interval N+1,
    # so the very first result always reports no gNB regardless of signal strength.
    times = [0.0, 0.1]
    dataframes = [
        make_gnb_trace(times, rsrp_values=[-70, -70]),
        make_gnb_trace(times, rsrp_values=[-90, -90]),
    ]
    simDataframes = [dataframes]

    result = simulator_3gpp.simulate_user(
        user=0, simDataframes=simDataframes, intervals=times,
        Hys=2, A3Offset=3, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.05,
        packetSize=100, penalty_dict={"Latency": 0.02},
    )

    assert result[0]["GNodeB"] is None
    assert result[1]["GNodeB"] == 0  # connects to the stronger gNB (index 0) one interval later


def test_simulate_user_stays_connected_without_a3_trigger():
    # gNB1 is close to gNB0 in strength but never crosses the A3 threshold, so no handover occurs.
    times = [0.0, 0.1, 0.2, 0.3]
    dataframes = [
        make_gnb_trace(times, rsrp_values=[-70, -70, -70, -70]),
        make_gnb_trace(times, rsrp_values=[-72, -72, -72, -72]),
    ]
    simDataframes = [dataframes]

    result = simulator_3gpp.simulate_user(
        user=0, simDataframes=simDataframes, intervals=times,
        Hys=2, A3Offset=3, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.05,
        packetSize=100, penalty_dict={"Latency": 0.02},
    )

    assert all(r["GNodeB"] == 0 for r in result[1:])
    assert all(r["Handovers"] == 0 for r in result)


def test_simulate_user_performs_handover_when_a3_condition_holds_through_ttt():
    # gNB1 briefly dips then becomes strong enough (>= connected + A3Offset + Hys) and
    # stays there through the TTT window, triggering a handover from gNB0 to gNB1.
    times = [round(0.1 * i, 2) for i in range(10)]
    dataframes = [
        make_gnb_trace(times, rsrp_values=[-70] * 10),
        make_gnb_trace(times, rsrp_values=[-90] + [-60] * 9),
    ]
    simDataframes = [dataframes]

    result = simulator_3gpp.simulate_user(
        user=0, simDataframes=simDataframes, intervals=times,
        Hys=1, A3Offset=1, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.05,
        packetSize=100, penalty_dict={"Latency": 0.02},
    )

    connected_gnbs = [r["GNodeB"] for r in result]
    assert connected_gnbs[1] == 0  # starts on gNB 0
    assert connected_gnbs[-1] == 1  # ends up handed over to gNB 1
    assert any(r["Handovers"] for r in result)


def serving_cell_sequence(result):
    """Serving gNBs in order of use, without repeats and without the unattached start."""
    cells = []
    for r in result:
        gnb = r["GNodeB"]
        if gnb is not None and (not cells or cells[-1] != gnb):
            cells.append(gnb)
    return cells


def test_simulate_user_can_hand_over_again_after_first_handover():
    # Regression: handover_started was never reset, so a UE could hand over at most once.
    # gNB 0 is strong, then gNB 1, then gNB 0 again (30 dB swings, A3 margin is 8 dB).
    times = [round(0.1 * i, 2) for i in range(30)]
    dataframes = [
        make_gnb_trace(times, rsrp_values=[-70] * 10 + [-100] * 10 + [-70] * 10),
        make_gnb_trace(times, rsrp_values=[-100] * 10 + [-70] * 10 + [-100] * 10),
    ]
    simDataframes = [dataframes]

    result = simulator_3gpp.simulate_user(
        user=0, simDataframes=simDataframes, intervals=times,
        Hys=5, A3Offset=3, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.1,
        packetSize=100, penalty_dict={"Latency": 0.02},
    )

    assert serving_cell_sequence(result) == [0, 1, 0]


def handover_rows(result):
    """Indices of result rows whose serving cell differs from the previous row's cell."""
    return [
        i for i in range(1, len(result))
        if result[i - 1]["GNodeB"] is not None and result[i]["GNodeB"] != result[i - 1]["GNodeB"]
    ]


def assert_one_latency_penalty_per_handover(result, base_latency=0.01, penalty=0.02):
    hos = handover_rows(result)
    assert len(hos) == 2
    penalized = [i for i, r in enumerate(result) if r["Latency"] > base_latency + 1e-9]
    assert penalized == hos
    for i in hos:
        assert result[i]["Latency"] == pytest.approx(base_latency + penalty)


def test_simulate_user_adds_latency_penalty_once_per_handover():
    # Regression: penalty_dict key "Latency" did not match the trace column "LatencySum",
    # so the 20 ms handover penalty was never applied.
    times = [round(0.1 * i, 2) for i in range(30)]
    dataframes = [
        make_gnb_trace(times, rsrp_values=[-70] * 10 + [-100] * 10 + [-70] * 10),
        make_gnb_trace(times, rsrp_values=[-100] * 10 + [-70] * 10 + [-100] * 10),
    ]

    result = simulator_3gpp.simulate_user(
        user=0, simDataframes=[dataframes], intervals=times,
        Hys=5, A3Offset=3, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.1,
        packetSize=100, penalty_dict={"Latency": 0.020},
    )

    assert_one_latency_penalty_per_handover(result)
    # The penalty changes only the result rows, never the shared input traces.
    for df in dataframes:
        assert (df["LatencySum"] == 0.01).all()


def test_simulate_3gpp_handover_passes_penalty_dict_to_each_ue(tmp_path, monkeypatch):
    # Regression: the pool call passed only 10 positional arguments, so every A3 UE ran
    # with penalty_dict=None and never received the handover penalty.
    seen = []

    class StopAfterFirstUe(Exception):
        pass

    def fake_simulate_user(user, simDataframes, intervals, Hys, A3Offset, NrMeasureInt, interval,
                           DECISION_PARAMETER, TTT, penalty_time, bands=None, packetSize=None,
                           penalty_dict=None):
        seen.append(penalty_dict)
        raise StopAfterFirstUe

    class SynchronousPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def apply_async(self, func, args=(), kwds=None):
            func(*args, **(kwds or {}))

    monkeypatch.setattr(simulator_3gpp, "simulate_user", fake_simulate_user)
    monkeypatch.setattr(simulator_3gpp.mp, "Pool", SynchronousPool)

    with pytest.raises(StopAfterFirstUe):
        simulator_3gpp.simulate_3gpp_handover(
            nUEs=1, traces_sim_folder=str(tmp_path), nGnbs=1, Hys=5, A3Offset=3,
            NrMeasureInt=0.1, interval=0.1, DECISION_PARAMETER="Rsrp", TTT=0.1,
            penalty_time=0.1, intervals=[0.0], simDataframes=[[]], scenario=None,
            packetSize=1000, penalty_dict={"Latency": 0.020},
        )

    assert seen == [{"Latency": 0.020}]


# Bug 3: after the A3 trigger, `continue` skipped the update of connected_gnb, so the next
# output row repeated the previous row and one trace row was never written.
SLOW_0_1_0 = ([-70] * 10 + [-100] * 10 + [-70] * 10, [-100] * 10 + [-70] * 10 + [-100] * 10)
FAST_PING_PONG = ([-70] * 10 + [-100] * 3 + [-70] * 17, [-100] * 10 + [-70] * 3 + [-100] * 17)


def run_a3(rsrp_gnb0, rsrp_gnb1):
    times = [round(0.1 * i, 2) for i in range(len(rsrp_gnb0))]
    dataframes = [make_gnb_trace(times, rsrp_gnb0), make_gnb_trace(times, rsrp_gnb1)]
    result = simulator_3gpp.simulate_user(
        user=0, simDataframes=[dataframes], intervals=times,
        Hys=5, A3Offset=3, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.1,
        packetSize=100, penalty_dict={"Latency": 0.020},
    )
    return times, result


@pytest.mark.parametrize("trace, expected_rows", [(SLOW_0_1_0, [14, 24]), (FAST_PING_PONG, [14, 17])])
def test_simulate_user_handover_timing_is_unchanged(trace, expected_rows):
    # Pins the A3 decision timing of the released code (TTT start skipped in the trigger step).
    # The Bug 3 fix must change only recorded data, never when the UE hands over.
    _, result = run_a3(*trace)
    assert serving_cell_sequence(result) == [0, 1, 0]
    assert handover_rows(result) == expected_rows


@pytest.mark.parametrize("trace", [SLOW_0_1_0, FAST_PING_PONG])
def test_simulate_user_writes_each_trace_row_exactly_once(trace):
    # Output row i holds the serving-cell trace row of step i-1 (one-step delay by design).
    # Row 1 is the first-attach row (no data yet), so the check starts at row 2.
    times, result = run_a3(*trace)
    assert [r["System Time"] for r in result[2:]] == times[1:-1]


def test_simulate_user_fast_ping_pong_applies_penalty_once_per_handover():
    # A3 fires in the step right after a handover; the penalized row must not be written twice.
    _, result = run_a3(*FAST_PING_PONG)
    assert_one_latency_penalty_per_handover(result)

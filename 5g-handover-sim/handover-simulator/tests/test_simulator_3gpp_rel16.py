import simulator_3gpp_rel16
from test_simulator_3gpp import assert_one_latency_penalty_per_handover, make_gnb_trace, serving_cell_sequence


def run_cho(rsrp_gnb0, rsrp_gnb1):
    times = [round(0.1 * i, 2) for i in range(len(rsrp_gnb0))]
    dataframes = [
        make_gnb_trace(times, rsrp_values=rsrp_gnb0),
        make_gnb_trace(times, rsrp_values=rsrp_gnb1),
    ]
    return simulator_3gpp_rel16.simulate_user(
        user=0, simDataframes=[dataframes], intervals=times,
        Hys=5, A3Offset=3, NrMeasureInt=0.1, interval=0.1,
        DECISION_PARAMETER="Rsrp", TTT=0.1, penalty_time=0.1,
        bands=["FR1", "FR1"], packetSize=100, penalty_dict={"Latency": 0.02},
    )


def test_cho_performs_one_handover():
    result = run_cho([-70] * 10 + [-100] * 10, [-100] * 10 + [-70] * 10)

    assert serving_cell_sequence(result) == [0, 1]
    assert result[-1]["Handovers"] == 1


def test_cho_can_hand_over_again_after_first_handover():
    # Regression: handover_started was never reset, so a UE could hand over at most once.
    # gNB 0 is strong, then gNB 1, then gNB 0 again (30 dB swings, A3 margin is 8 dB).
    result = run_cho(
        [-70] * 10 + [-100] * 10 + [-70] * 10,
        [-100] * 10 + [-70] * 10 + [-100] * 10,
    )

    assert serving_cell_sequence(result) == [0, 1, 0]
    assert result[-1]["Handovers"] == 2


def test_cho_adds_latency_penalty_once_per_handover():
    # Regression: penalty_dict key "Latency" did not match the trace column "LatencySum".
    result = run_cho(
        [-70] * 10 + [-100] * 10 + [-70] * 10,
        [-100] * 10 + [-70] * 10 + [-100] * 10,
    )

    assert_one_latency_penalty_per_handover(result)

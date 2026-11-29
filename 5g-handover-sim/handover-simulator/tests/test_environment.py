import numpy as np
import pandas as pd
import pytest

from environment import Environment, quantize_occupation, quantize_rsrp


def make_gnb_df(throughput, rsrp, n_rows=2):
    return pd.DataFrame({
        "Throughput": [throughput] * n_rows,
        "Rsrp": [rsrp] * n_rows,
        "LatencySum": [0.01] * n_rows,
        "JitterSum": [0.001] * n_rows,
        "RxPackets": [10] * n_rows,
        "RxBytes": [1000] * n_rows,
        "TxPackets": [10] * n_rows,
        "TxBytes": [1000] * n_rows,
        "LostPacketsDiff": [0] * n_rows,
        "Distance": [100.0] * n_rows,
    })


def make_environment(scenario, ue_throughputs_rsrp, interval_duration=1.0, packet_size=100):
    """ue_throughputs_rsrp: list (per UE) of list (per gNB) of (throughput, rsrp) tuples."""
    dataframe = [
        [make_gnb_df(thr, rsrp) for thr, rsrp in per_gnb]
        for per_gnb in ue_throughputs_rsrp
    ]
    nUes = len(ue_throughputs_rsrp)
    return Environment(
        dataframe=dataframe, intervals=[0, 1], scenario=scenario,
        nUes=nUes, interval_duration=interval_duration, packet_size=packet_size,
    )


def test_init_sets_expected_defaults(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    assert env.ue_actions == [-1]
    assert env.connections == [-1]
    assert env.gnb_occupation == [0, 0]
    assert env.current_interval == 0
    assert env.timer == 0


def test_get_current_interval(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.current_interval = 1
    assert env.get_current_interval() == (1, 1)


def test_set_action(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.set_action(0, 1)
    assert env.ue_actions[0] == 1


def test_reset_restores_initial_state(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.set_action(0, 1)
    env.connections[0] = 1
    env.gnb_occupation[0] = 0.9
    env.current_interval = 1
    env.timer = 5

    env.reset()

    assert env.ue_actions == [-1]
    assert env.connections == [-1]
    assert env.gnb_occupation == [0, 0]
    assert env.current_interval == 0
    assert env.timer == 0


def test_is_done_true_on_last_interval(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.current_interval = 1  # last index of intervals=[0, 1]
    assert env.is_done() is True


def test_is_done_false_before_last_interval(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.current_interval = 0
    assert env.is_done() is False


def test_calculate_datarate_occupation_sums_only_connected_ues(scenario):
    env = make_environment(scenario, [
        [(10.0e6, -70), (0, -140)],
        [(50.0e6, -70), (0, -140)],
    ])
    env.connections = [0, -1]  # only UE0 counted for gNB0
    occupation = env.calculate_datarate_occupation(0)
    gnb_capacity = 20.0e6 * 4  # GNB_Bandwidth_Hz * SPECTRAL_EFFICIENCY
    assert occupation == pytest.approx(10.0e6 / gnb_capacity)


def test_calculate_bandwidth_occupation_based_on_ue_actions(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]] * 3)
    env.ue_actions = [0, 0, 1]
    occupation_gnb0 = env.calculate_bandwidth_occupation(0)
    user_bw = scenario["bands"][0]["User_Bandwidth_Hz"]
    gnb_bw = scenario["bands"][0]["GNB_Bandwidth_Hz"]
    assert occupation_gnb0 == pytest.approx((2 * user_bw) / gnb_bw)


def test_calculate_bandwidth_occupation_consolidated_based_on_connections(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]] * 3)
    env.connections = [0, -1, -1]
    occupation_gnb0 = env.calculate_bandwidth_occupation_consolidated(0)
    user_bw = scenario["bands"][0]["User_Bandwidth_Hz"]
    gnb_bw = scenario["bands"][0]["GNB_Bandwidth_Hz"]
    assert occupation_gnb0 == pytest.approx(user_bw / gnb_bw)


# Table 9 of Rua-Estevez et al. (OJCOMS 2026): RSRP (dBm) -> input value.
# The last row of the table prints "r >= -120"; it must be "r <= -120" (else it overlaps every row).
@pytest.mark.parametrize("rsrp, expected", [
    (-15.0, 0.0), (-59.99, 0.0),            # r > -60
    (-60.0, 0.25), (-79.99, 0.25),          # -80 < r <= -60
    (-80.0, 0.5), (-99.99, 0.5),            # -100 < r <= -80
    (-100.0, 0.75), (-119.99, 0.75),        # -120 < r <= -100
    (-120.0, 1.0), (-140.0, 1.0),           # r <= -120
    (float("-inf"), 1.0),                   # no measurement: weakest level
])
def test_quantize_rsrp_follows_table_9(rsrp, expected):
    assert quantize_rsrp(rsrp) == expected


# Table 10: occupation -> input value.
@pytest.mark.parametrize("occupation, expected", [
    (0.0, 0.0),
    (1e-9, 0.25), (0.5, 0.25),              # 0 < rho <= 0.5
    (0.500001, 0.5), (0.75, 0.5),           # 0.5 < rho <= 0.75
    (0.750001, 0.75), (0.999, 0.75),        # 0.75 < rho < 1
    (1.0, 1.0), (2.5, 1.0),                 # rho >= 1
])
def test_quantize_occupation_follows_table_10(occupation, expected):
    assert quantize_occupation(occupation) == expected


def test_get_observation_uses_table_9_and_table_10(scenario):
    # Input layer of 2g + 1 values (Sec. V-A): g RSRP levels, the serving gNB, g occupation levels.
    env = make_environment(scenario, [[(10.0e6, -50), (0, -90)]])
    env.connections[0] = 1
    env.gnb_occupation = [0, 0.6]

    observation = env.get_observation(0)

    np.testing.assert_array_equal(observation, np.array([0.0, 0.5, 1, 0.0, 0.5], dtype=np.float32))


def test_get_observation_separates_strong_and_weak_rsrp_below_minus_60(scenario):
    # Released code: every RSRP below -60 dBm gave the same level (issue 1).
    env = make_environment(scenario, [[(10.0e6, -65), (0, -110)]])
    obs = env.get_observation(0)
    assert obs[0] != obs[1]


def test_step_admits_ues_sequentially_and_updates_occupation(scenario):
    env = make_environment(scenario, [
        [(10.0e6, -70), (0, -140)],
        [(50.0e6, -70), (0, -140)],
    ])
    env.ue_actions = [0, 0]

    env.step()

    gnb_capacity = 20.0e6 * 4
    assert env.connections == [0, 0]
    assert env.gnb_occupation[0] == pytest.approx((10.0e6 + 50.0e6) / gnb_capacity)
    assert env.gnb_occupation[1] == 0
    assert env.current_interval == 1
    assert env.timer == pytest.approx(1.0)


def test_step_rejects_ue_when_gnb_would_be_overloaded(scenario):
    env = make_environment(scenario, [
        [(70.0e6, -70), (0, -140)],
        [(70.0e6, -70), (0, -140)],
    ])
    env.ue_actions = [0, 0]

    env.step()

    # UE0 fits alone (70e6 / 80e6 < 0.99), but admitting UE1 on top would exceed capacity
    assert env.connections == [0, -1]


def test_get_reward_mismatch_between_action_and_connection_is_penalized(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.ue_actions[0] = 0
    env.connections[0] = -1
    assert env.get_reward(0) == -1


def test_get_reward_unconnected_ue_is_penalized(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.ue_actions[0] = -1
    env.connections[0] = -1
    assert env.get_reward(0) == -1


def test_get_reward_overloaded_gnb_is_penalized(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.ue_actions[0] = 0
    env.connections[0] = 0
    env.gnb_occupation[0] = 1.0
    assert env.get_reward(0) == -1


def test_get_reward_scales_with_throughput(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.ue_actions[0] = 0
    env.connections[0] = 0
    env.gnb_occupation[0] = 0.5
    assert env.get_reward(0) == pytest.approx(10.0e6 / 3.85e8)


def test_get_reward_degrades_when_consolidated_and_over_capacity(scenario):
    env = make_environment(scenario, [[(10.0e6, -70), (0, -140)]])
    env.consolidate_directly = True
    env.ue_actions[0] = 0
    env.connections[0] = 0
    env.gnb_occupation[0] = 2.0

    reward = env.get_reward(0)

    base_reward = 10.0e6 / 3.85e8
    expected = base_reward * (1 / 2.0)
    assert reward == pytest.approx(expected)


# ---- Handover cost in the DDQN (issues 4-6) and minimum stay (issue 7), 2026-11-28 ----

def make_switching_env(scenario, penalty_dict, penalty_time, n_rows=4, min_stay=0):
    dataframe = [[make_gnb_df(10.0e6, -70, n_rows), make_gnb_df(20.0e6, -70, n_rows)]]
    for df in dataframe[0]:
        for c in ("RxPackets", "RxBytes", "TxPackets", "TxBytes"):
            df[c + "Diff"] = df[c]
    return Environment(dataframe=dataframe, intervals=list(range(n_rows)), scenario=scenario, nUes=1,
                       interval_duration=0.1, packet_size=100, penalty_dict=penalty_dict,
                       penalty_time=penalty_time, min_stay=min_stay)


def test_reward_on_a_handover_step_uses_the_interrupted_throughput(scenario):
    env = make_switching_env(scenario, {"Interruption": 1.0}, 0.02)
    env.set_action(0, 0); env.step()                      # first attach: not a handover
    assert env.get_reward(0) == pytest.approx(10.0e6 / 3.85e8)
    env.set_action(0, 1); env.step()                      # handover 0 -> 1
    assert env.get_reward(0) == pytest.approx(0.8 * 20.0e6 / 3.85e8)
    env.set_action(0, 1); env.step()                      # 20 ms timer is over
    assert env.get_reward(0) == pytest.approx(20.0e6 / 3.85e8)


def test_reward_with_the_released_latency_penalty_is_unchanged(scenario):
    env = make_switching_env(scenario, {"Latency": 0.020}, 0.1)
    env.set_action(0, 0); env.step()
    env.set_action(0, 1); env.step()
    assert env.get_reward(0) == pytest.approx(20.0e6 / 3.85e8)


def record_switch(env):
    env.start_trace_recording()
    for gnb in (0, 1, 1):
        env.set_action(0, gnb)
        env.step()
    env.stop_trace_recording()
    return env.get_traces()[0]


def test_traces_use_the_configured_latency_penalty(scenario):
    # Released code: +0.020 hard-coded, whatever penalty_dict held.
    trace = record_switch(make_switching_env(scenario, {"Latency": 0.050}, 0.1))
    np.testing.assert_allclose(trace["Latency"].to_numpy(), [0.01, 0.06, 0.01, 0.01])  # step() records one extra row at the end


def test_traces_apply_the_interruption_on_the_handover_row(scenario):
    trace = record_switch(make_switching_env(scenario, {"Interruption": 1.0}, 0.02))
    np.testing.assert_allclose(trace["Throughput"].to_numpy(), [10.0e6, 16.0e6, 20.0e6, 20.0e6])
    np.testing.assert_allclose(trace["Latency"].to_numpy(), [0.01, 0.012, 0.01, 0.01])


@pytest.mark.parametrize("min_stay, executed", [
    (0, [0, 1, 0, 1, 0, 1]),   # released: the action is executed at every step
    (3, [0, 0, 0, 1, 1, 1]),   # at least 3 intervals on a cell before the next handover
])
def test_min_stay_holds_the_serving_cell(scenario, min_stay, executed):
    env = make_switching_env(scenario, None, 0.1, n_rows=7, min_stay=min_stay)
    got = []
    for wanted in (0, 1, 0, 1, 0, 1):
        action = env.allowed_action(0, wanted)
        env.set_action(0, action)
        env.step()
        got.append(env.connections[0])
    assert got == executed


def test_min_stay_does_not_block_the_first_attach(scenario):
    env = make_switching_env(scenario, None, 0.1, min_stay=5)
    assert env.allowed_action(0, 1) == 1


def test_trace_columns_keep_the_released_order(scenario):
    trace = record_switch(make_switching_env(scenario, {"Latency": 0.020}, 0.1))
    assert list(trace.columns[-5:]) == ["RxPacketsAcc", "RxBytesAcc", "TxPacketsAcc", "TxBytesAcc", "Handovers"]
    assert trace["Handovers"].tolist() == [0, 1, 1, 1]


def test_trace_row_without_a_serving_gnb_has_no_data(scenario):
    # Released code: get_gnb_data(-1, ...) read dataframes[-1], i.e. the last gNB's row, for a UE
    # without a gNB, and wrote GNodeB = -1 (simulate_user_restricted then read gnbResults_list[-1]).
    # Now: GNodeB NaN and zero data, as A3 writes it; the first attach is not a handover.
    env = make_switching_env(scenario, {"Latency": 0.020}, 0.1)
    env.start_trace_recording()
    env.actions = [[-1], [1], [1]]
    trace = env.get_traces()[0]
    assert pd.isna(trace["GNodeB"].iloc[0])
    assert trace["Throughput"].iloc[0] == 0 and trace["RxBytesDiff"].iloc[0] == 0 and trace["Latency"].iloc[0] == 0
    assert pd.isna(trace["Rsrp"].iloc[0])
    assert trace["GNodeB"].iloc[1] == 1 and trace["Throughput"].iloc[1] == 20.0e6
    assert trace["Latency"].iloc[1] == pytest.approx(0.01)  # no handover penalty for the first attach
    assert trace["Handovers"].tolist() == [0, 0, 0]

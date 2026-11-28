"""DDQN throughput outputs.

throughput.csv / throughput.png: mean aggregate throughput of each training episode.
throughput_test.csv / throughput_test.png: aggregate throughput of each evaluation interval.

The released code produced empty plots: `episode_traces` was never filled during training (every
episode value was NaN), and `traces` was plotted before evaluate_agents() filled it.
"""
import numpy as np
import pandas as pd
import pytest

import simulator_gti_dqn as sgd
from test_ddqn_schedule import INTERVAL, _patch, build, make_traces


def test_step_throughput_sums_serving_gnb_throughput(scenario):
    traces = make_traces(3, 2, 50)
    env, _, _, _ = build(scenario, traces, 3)
    env.reset()
    env.connections = [0, 1, -1]  # UE 2 has no serving gNB: it adds 0
    env.current_interval = 5      # env.step() has just processed interval 4
    expected = traces[0][0]["Throughput"].iloc[4] + traces[1][1]["Throughput"].iloc[4]
    assert sgd.step_throughput(env, 3) == pytest.approx(expected)


def test_train_agents_reports_mean_throughput_per_episode(scenario):
    traces = make_traces(3, 2, 250)
    env, agents, intervals, _ = build(scenario, traces, 3)
    per_step = []
    real_step = env.step

    def recording_step():
        real_step()
        k = env.current_interval - 1
        per_step.append(sum(traces[u][g]["Throughput"].iloc[k] for u, g in enumerate(env.connections) if g != -1))

    env.step = recording_step
    _, thr, _ = sgd.train_agents(env, agents, intervals, 3, 3)
    # len(intervals) - 1 steps per episode: the released extra step after reset is gone.
    expected = np.asarray(per_step).reshape(3, len(intervals) - 1).mean(axis=1)
    np.testing.assert_allclose(thr, expected)
    assert np.all(np.asarray(thr) > 0)


def test_simulation_writes_throughput_files_with_data(scenario, tmp_path, monkeypatch):
    traces = make_traces(2, 2, 200)
    intervals = traces[0][0]["Time"].unique()
    _patch(monkeypatch, scenario)
    sgd.simulate_gti_dqn_handover(2, False, str(tmp_path), 2, INTERVAL, traces, intervals, scenario, 1000,
                                  {"Latency": 0.020}, 0.1, episodes=3, train_stride=10, online_eval=False)
    out = tmp_path / "results" / "DDQN"

    train_thr = pd.read_csv(out / "throughput.csv").iloc[:, 0].to_numpy()
    assert len(train_thr) == 3
    assert np.isfinite(train_thr).all()

    test_thr = pd.read_csv(out / "throughput_test.csv").iloc[:, 0].to_numpy()
    ideal = [pd.read_csv(out / "ue-ideal" / f"UE-{u}.csv")["Throughput"].to_numpy() for u in range(2)]
    assert len(test_thr) == len(ideal[0]) > 0
    np.testing.assert_allclose(test_thr, ideal[0] + ideal[1])
    for png in ("throughput.png", "throughput_test.png"):
        assert (out / png).is_file(), png

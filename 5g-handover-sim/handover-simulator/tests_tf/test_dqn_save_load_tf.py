"""Saving and reloading real DQN agents: a reloaded agent must continue exactly where it stopped."""
import os
import random
import sys

import numpy as np
import pytest

_keras = sys.modules.get("keras")
if _keras is not None and getattr(_keras, "__file__", None) is None:
    pytest.skip("keras is a stand-in from tests/conftest.py; run tests_tf on its own", allow_module_level=True)
pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
import simulator_gti_dqn as sgd  # noqa: E402
from dqn import DQNAgent  # noqa: E402
from environment import Environment  # noqa: E402
from test_ddqn_schedule import INTERVAL, make_traces  # noqa: E402

SCENARIO = {
    "scenario_dimensions": {"min_x": 0.0, "max_x": 1000.0, "min_y": 0.0, "max_y": 1000.0},
    "bands": [{"Band_ID": 0, "Central_Frequency_Hz": 2.0e9, "User_Bandwidth_Hz": 5.0e6, "GNB_Bandwidth_Hz": 20.0e6},
              {"Band_ID": 1, "Central_Frequency_Hz": 3.5e9, "User_Bandwidth_Hz": 5.0e6, "GNB_Bandwidth_Hz": 20.0e6}],
    "gnbs": [{"GNB_ID": 0, "Position_X": 0.0, "Position_Y": 0.0, "Position_Z": 10.0, "Band_ID": 0,
              "Transmission_Power_dBm": 30.0, "Type": "macro"},
             {"GNB_ID": 1, "Position_X": 500.0, "Position_Y": 500.0, "Position_Z": 10.0, "Band_ID": 1,
              "Transmission_Power_dBm": 30.0, "Type": "macro"}],
}


def trained_agent() -> DQNAgent:
    keras.utils.set_random_seed(0)
    agent = DQNAgent(8, 17)
    rng = np.random.default_rng(1)
    for k in range(150):
        agent.remember(rng.integers(0, 5, 17).astype(np.float32), int(rng.integers(8)),
                       float(rng.uniform(-1, 1)), rng.integers(0, 5, 17).astype(np.float32), False)
    for _ in range(3):
        agent.replay(100)  # trains, so the Adam optimizer has state to restore
    return agent


def assert_same_agent(a: DQNAgent, b: DQNAgent) -> None:
    for net_a, net_b in ((a.policy_net, b.policy_net), (a.target_net, b.target_net)):
        for w_a, w_b in zip(net_a.get_weights(), net_b.get_weights()):
            assert np.array_equal(w_a, w_b)
    opt_a, opt_b = a.policy_net.optimizer.variables, b.policy_net.optimizer.variables
    assert len(opt_a) == len(opt_b) == 14
    for v_a, v_b in zip(opt_a, opt_b):
        assert np.array_equal(np.asarray(v_a), np.asarray(v_b))
    assert (a.epsilon, a.replay_counter, len(a.memory)) == (b.epsilon, b.replay_counter, len(b.memory))


def test_reload_restores_weights_optimizer_and_state(tmp_path):
    a = trained_agent()
    sgd.save_agents([a], str(tmp_path))
    b = DQNAgent(8, 17, epsilon=0.01)
    sgd.load_agents([b], str(tmp_path))
    assert_same_agent(a, b)


def test_one_replay_after_reload_matches_original(tmp_path):
    a = trained_agent()
    sgd.save_agents([a], str(tmp_path))
    b = DQNAgent(8, 17, epsilon=0.01)
    sgd.load_agents([b], str(tmp_path))
    random.seed(5)
    a.replay(100)
    random.seed(5)
    b.replay(100)
    assert_same_agent(a, b)


def test_frozen_eval_after_reload_equals_frozen_eval_after_training(tmp_path):
    traces = make_traces(2, 2, 150)
    intervals = traces[0][0]["Time"].unique()

    def env():
        return Environment(traces, intervals, SCENARIO, 2, INTERVAL, 1000, penalty_dict={"Latency": 0.020}, penalty_time=0.1)

    keras.utils.set_random_seed(0)
    agents = [DQNAgent(2, 5) for _ in range(2)]
    sgd.train_agents(env(), agents, intervals, 2, 2)
    sgd.save_agents(agents, str(tmp_path))
    after_training = sgd.evaluate_agents(env(), agents, 2, [[], []], online=False)

    reloaded = [DQNAgent(2, 5, epsilon=0.01) for _ in range(2)]
    sgd.load_agents(reloaded, str(tmp_path))
    after_reload = sgd.evaluate_agents(env(), reloaded, 2, [[], []], online=False)
    for t1, t2 in zip(after_training, after_reload):
        assert t1.equals(t2)

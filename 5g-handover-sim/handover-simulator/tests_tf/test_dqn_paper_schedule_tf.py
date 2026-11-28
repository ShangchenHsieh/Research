"""DQNAgent hyper-parameters and per-episode schedule of Table 6 (Rua-Estevez et al., OJCOMS 2026).

Table 6: learning rate 0.01; epsilon x 0.995 "at each episode" down to 0.01 (Sec. V-A);
target network synchronised every 10 episodes. The released code used Adam's default rate
(1e-3) and decayed epsilon / synced the target once per replay() call.
"""
import sys

import numpy as np
import pytest

_keras = sys.modules.get("keras")
if _keras is not None and getattr(_keras, "__file__", None) is None:
    pytest.skip("keras is a stand-in from tests/conftest.py; run tests_tf on its own", allow_module_level=True)
pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")

from dqn import DQNAgent  # noqa: E402


def make_agent(n_memory: int = 150) -> DQNAgent:
    keras.utils.set_random_seed(0)
    a = DQNAgent(4, 9)
    rng = np.random.default_rng(1)
    for _ in range(n_memory):
        a.remember(rng.random(9).astype(np.float32), int(rng.integers(4)), float(rng.random()),
                   rng.random(9).astype(np.float32), False)
    return a


def same_weights(a, b) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a.get_weights(), b.get_weights()))


def test_adam_uses_table_6_learning_rate():
    a = make_agent(0)
    assert float(keras.ops.convert_to_numpy(a.policy_net.optimizer.learning_rate)) == pytest.approx(0.01)


def test_target_starts_as_copy_of_policy():
    assert same_weights(make_agent(0).policy_net, make_agent(0).target_net)


def test_replay_neither_decays_epsilon_nor_syncs_target():
    a = make_agent()
    a.replay(100)
    a.replay(100)
    assert a.epsilon == 0.9
    assert not same_weights(a.policy_net, a.target_net)  # policy trained, target untouched


def test_end_episode_decays_epsilon_down_to_minimum():
    a = make_agent(0)
    a.end_episode()
    assert a.epsilon == pytest.approx(0.9 * 0.995)
    for _ in range(2000):
        a.end_episode()
    assert a.epsilon == pytest.approx(a.epsilon_min, rel=0.01)


def test_end_episode_syncs_target_every_sync_rate_episodes():
    a = make_agent()
    for episode in range(1, 11):
        a.replay(100)  # changes the policy network
        a.end_episode()
        assert same_weights(a.policy_net, a.target_net) == (episode == 10), episode
    assert a.episode_counter == 10

"""The DQN fast path (direct and batched network calls) must compute what the released code computes.

The reference functions below copy the released logic of DQNAgent.act() and DQNAgent.replay()
(dqn.py at upstream ed7d43c), which call predict() on one sample at a time.
"""
import random
import sys

import numpy as np
import pytest

_keras = sys.modules.get("keras")
if _keras is not None and getattr(_keras, "__file__", None) is None:
    pytest.skip("keras is a stand-in from tests/conftest.py; run tests_tf on its own", allow_module_level=True)
pytest.importorskip("tensorflow")
keras = pytest.importorskip("keras")

from dqn import DQNAgent  # noqa: E402

N_GNBS, N_STATES = 8, 17
RTOL, ATOL = 1e-5, 1e-6


def make_observations(rng: np.random.Generator, n: int) -> np.ndarray:
    """Float32 arrays with integer values, as Environment.get_observation returns:
    8 quantized RSRP levels, the serving gNB (-1..7), 8 occupation levels.
    (Integer levels as in the released code; the network computation does not depend on the scale.)"""
    rsrp = rng.choice([0, 4], size=(n, N_GNBS))
    serving = rng.integers(-1, N_GNBS, size=(n, 1))
    occupation = rng.integers(0, 5, size=(n, N_GNBS))
    return np.hstack([rsrp, serving, occupation]).astype(np.float32)


def released_act_greedy(agent: DQNAgent, state: np.ndarray) -> int:
    state = np.reshape(state, (1, -1))
    return int(np.argmax(agent.policy_net.predict(state, verbose=0)[0]))


def released_replay_targets(agent: DQNAgent, minibatch: list) -> tuple[np.ndarray, np.ndarray]:
    states, q_values = [], []
    for state, action, reward, next_state, done in minibatch:
        state = np.reshape(state, (1, -1))
        next_state = np.reshape(next_state, (1, -1))
        policy_q_values = agent.policy_net.predict(state, verbose=0)
        # Released DQNAgent.get_target_q_value (removed as unused): max_a' Q(s', a'; target).
        target_q_value = reward + agent.gamma * np.amax(agent.target_net.predict(next_state, verbose=0))
        if done:
            policy_q_values[0][action] = reward
        else:
            policy_q_values[0][action] = target_q_value
        states.append(state[0])
        q_values.append(policy_q_values[0])
    return np.array(states), np.array(q_values)


@pytest.fixture
def agent() -> DQNAgent:
    keras.utils.set_random_seed(0)
    a = DQNAgent(N_GNBS, N_STATES)
    rng = np.random.default_rng(1)
    obs, nxt = make_observations(rng, 150), make_observations(rng, 150)
    for k in range(150):
        a.remember(obs[k], int(rng.integers(N_GNBS)), float(rng.uniform(-1, 1)), nxt[k], k == 7)
    return a


def test_act_matches_predict(agent: DQNAgent) -> None:
    agent.epsilon = 0.0
    for state in make_observations(np.random.default_rng(2), 50):
        assert agent.act(state) == released_act_greedy(agent, state)


def test_replay_targets_match_reference(agent: DQNAgent) -> None:
    minibatch = agent.memory[:100]  # includes the done=True entry at index 7
    states, q_values = agent._replay_targets(minibatch)
    ref_states, ref_q = released_replay_targets(agent, minibatch)
    assert states.dtype == ref_states.dtype and states.shape == (100, N_STATES)
    assert np.array_equal(states, ref_states)
    assert q_values.dtype == ref_q.dtype and q_values.shape == (100, N_GNBS)
    np.testing.assert_allclose(q_values, ref_q, rtol=RTOL, atol=ATOL)


def test_replay_draws_same_minibatch_and_side_effects(agent: DQNAgent, monkeypatch) -> None:
    random.seed(0)
    expected_batch = random.sample(agent.memory, 100)
    ref_states, ref_q = released_replay_targets(agent, expected_batch)

    calls = []
    monkeypatch.setattr(agent.policy_net, "fit", lambda x, y, **kw: calls.append((x, y, kw)))
    eps_before = agent.epsilon
    random.seed(0)
    agent.replay(100)

    assert len(calls) == 1
    x, y, kw = calls[0]
    assert kw == {"batch_size": 100, "epochs": 1, "verbose": 0}
    assert np.array_equal(x, ref_states)
    np.testing.assert_allclose(y, ref_q, rtol=RTOL, atol=ATOL)
    # Epsilon decay and target sync moved to end_episode() (Table 6: per episode);
    # see test_dqn_paper_schedule_tf.py.
    assert agent.epsilon == eps_before
    assert agent.replay_counter == 1

"""DDQN training schedule: trace thinning and the extracted training/evaluation loops.

The released_* functions copy the loops of simulate_gti_dqn_handover() at upstream ed7d43c
(simulator_gti_dqn.py lines 53-109 and 172-224). Fake agents log every call, so these tests run
with the stand-in Keras from tests/conftest.py.
"""
import random

import numpy as np
import pandas as pd
import pytest

import simulator_gti_dqn as sgd
from environment import Environment

INTERVAL = 0.1


def make_traces(n_ues: int, n_gnbs: int, n_rows: int, seed: int = 0) -> list[list[pd.DataFrame]]:
    """Synthetic traces with the 13 trace columns plus the columns main.py adds."""
    rng = np.random.default_rng(seed)
    out = []
    for _u in range(n_ues):
        row = []
        for _g in range(n_gnbs):
            tx = np.cumsum(rng.integers(40, 50, n_rows)).astype(float)
            lost = np.cumsum(rng.integers(0, 2, n_rows)).astype(float)
            rx = tx - lost
            df = pd.DataFrame({
                "Time": np.round(INTERVAL * np.arange(1, n_rows + 1), 1),
                "TxBytes": tx * 1028, "TxPackets": tx, "RxBytes": rx * 1028, "RxPackets": rx,
                "LatencySum": rng.uniform(0.001, 0.02, n_rows), "LatencyLast": rng.uniform(0.001, 0.02, n_rows),
                "JitterSum": rng.uniform(0.0, 0.001, n_rows), "LostPackets": lost,
                "Distance": rng.uniform(10, 300, n_rows), "Rsrp": rng.uniform(-110, -40, n_rows),
                "UE Position": "0:0:1.5", "System Time": "2026-11-01 00:00:00",
            })
            for c in ("TxPackets", "TxBytes", "RxPackets", "RxBytes", "LostPackets"):
                df[c + "Diff"] = df[c].diff()
                df.loc[0, c + "Diff"] = df.loc[0, c]
            df["Throughput"] = (df["RxBytesDiff"] * 8) / INTERVAL
            row.append(df)
        out.append(row)
    return out


class FakeNet:
    def save_weights(self, path):
        pass


class FakeAgent:
    """Seeded random actions; logs act/remember/replay calls."""

    def __init__(self, n_actions: int, agent_id: int, log: list):
        self.rng = random.Random(agent_id)
        self.n_actions, self.id, self.log = n_actions, agent_id, log
        self.memory, self.epsilon = [], 0.9
        self.policy_net, self.target_net = FakeNet(), FakeNet()

    def act(self, observation):
        a = self.rng.randrange(self.n_actions)
        self.log.append(("act", self.id, tuple(np.asarray(observation).tolist()), a))
        return a

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))
        if len(self.memory) > 500:
            self.memory.pop(0)
        self.log.append(("remember", self.id, a, float(r), bool(done)))

    def replay(self, batch_size):
        self.log.append(("replay", self.id, len(self.memory)))


def released_train(env, agents, intervals, episodes, nUEs):
    rewards, thr_episode_list = [], []
    for e in range(episodes):
        env.reset()
        episode_rewards = [[] for _ in range(nUEs)]
        episode_traces = []
        for i, _ in enumerate(intervals):
            observations, actions, next_observations = [], [], []
            for ue_id in range(nUEs):
                observation = env.get_observation(ue_id)
                action = agents[ue_id].act(observation)
                env.set_action(ue_id, action)
                observations.append(observation)
                actions.append(action)
            env.step()
            for ue_id in range(nUEs):
                next_observation = env.get_observation(ue_id)
                reward = env.get_reward(ue_id)
                next_observations.append(next_observation)
                episode_rewards[ue_id].append(reward)
                agents[ue_id].remember(observations[ue_id], actions[ue_id], reward, next_observations[ue_id], False)
                if i % 100 == 0 and len(agents[ue_id].memory) > 100:
                    agents[ue_id].replay(100)
                done = env.is_done()
                if done:
                    env.reset()
                    break
        rewards.append(np.mean([np.mean(r) for r in episode_rewards]))
        thr_episode_list.append(np.mean([sum(it[ue]["Throughput"] for ue in range(nUEs)) for it in episode_traces]))
    return rewards, thr_episode_list, episode_rewards


def released_evaluate(env, agents, nUEs, episode_rewards):
    env.reset()
    env.start_trace_recording()
    while not env.is_done():
        observations, actions, next_observations = [], [], []
        i, _ = env.get_current_interval()
        for ue_id in range(nUEs):
            observation = env.get_observation(ue_id)
            action = agents[ue_id].act(observation)
            env.set_action(ue_id, action)
            observations.append(observation)
            actions.append(action)
        env.step()
        for ue_id in range(nUEs):
            next_observation = env.get_observation(ue_id)
            reward = env.get_reward(ue_id)
            next_observations.append(next_observation)
            episode_rewards[ue_id].append(reward)
            done = env.is_done()
            agents[ue_id].remember(observations[ue_id], actions[ue_id], reward, next_observations[ue_id], done)
            if i % 100 == 0 and len(agents[ue_id].memory) > 100:
                agents[ue_id].replay(100)
        done = env.is_done()
        if done:
            env.reset()
            break
    env.stop_trace_recording()
    return env.get_traces()


def build(scenario, traces, n_ues):
    intervals = traces[0][0]["Time"].unique()
    env = Environment(traces, intervals, scenario, n_ues, INTERVAL, 1000,
                      penalty_dict={"Latency": 0.020}, penalty_time=0.1)
    log = []
    agents = [FakeAgent(len(scenario["gnbs"]), k, log) for k in range(n_ues)]
    return env, agents, intervals, log


def test_thin_dataframes_takes_first_of_each_group():
    traces = make_traces(2, 2, 250)
    before = [[df.copy() for df in ue] for ue in traces]
    thin = sgd.thin_dataframes(traces, 100)
    for ue, ue_before, ue_thin in zip(traces, before, thin):
        for df, df_before, df_thin in zip(ue, ue_before, ue_thin):
            pd.testing.assert_frame_equal(df, df_before)  # input not modified
            expected = df.iloc[[0, 100, 200]].reset_index(drop=True)
            pd.testing.assert_frame_equal(df_thin, expected)
    for ue, ue_same in zip(traces, sgd.thin_dataframes(traces, 1)):
        for df, df_same in zip(ue, ue_same):
            pd.testing.assert_frame_equal(df, df_same)


def test_train_agents_matches_released_loop(scenario):
    traces = make_traces(3, 2, 250)
    env_r, agents_r, intervals, log_r = build(scenario, traces, 3)
    # Released bug: episode_traces is never filled, so every episode throughput is NaN.
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"), np.errstate(invalid="ignore"):
        ref = released_train(env_r, agents_r, intervals, 3, 3)
    assert np.isnan(ref[1]).all()
    env_n, agents_n, _, log_n = build(scenario, traces, 3)
    new = sgd.train_agents(env_n, agents_n, intervals, 3, 3)
    assert log_n == log_r  # the throughput fix does not change any agent call
    assert any(c[0] == "replay" for c in log_n)  # the replay path is exercised
    np.testing.assert_array_equal(new[0], ref[0])
    assert new[2] == ref[2]
    # new[1] (the fixed throughput) is checked in test_ddqn_throughput.py


def test_evaluate_agents_matches_released_loop(scenario):
    traces = make_traces(3, 2, 250)
    env_r, agents_r, _, log_r = build(scenario, traces, 3)
    rewards_r = [[0.5] for _ in range(3)]
    ref_traces = released_evaluate(env_r, agents_r, 3, rewards_r)
    env_n, agents_n, _, log_n = build(scenario, traces, 3)
    rewards_n = [[0.5] for _ in range(3)]
    new_traces = sgd.evaluate_agents(env_n, agents_n, 3, rewards_n, online=True)
    assert log_n == log_r
    assert rewards_n == rewards_r
    assert len(new_traces) == len(ref_traces) == 3
    for a, b in zip(new_traces, ref_traces):
        pd.testing.assert_frame_equal(a, b)


def test_frozen_evaluation_does_not_learn(scenario):
    traces = make_traces(2, 2, 250)
    env, agents, _, log = build(scenario, traces, 2)
    sgd.evaluate_agents(env, agents, 2, [[] for _ in range(2)], online=False)
    assert all(a.epsilon == 0.0 for a in agents)
    assert {c[0] for c in log} == {"act"}


# ---- Task 2: schedule parameters of simulate_gti_dqn_handover ----

import inspect  # noqa: E402
import itertools  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")


def _patch(monkeypatch, scenario, train_result=None):
    """Fake DQNAgent; spies on train_agents/evaluate_agents. Returns the call record."""
    log, ids, record = [], itertools.count(), {}
    monkeypatch.setattr(sgd, "DQNAgent", lambda n_gnbs, n_states, **kw: FakeAgent(n_gnbs, next(ids), log))
    real_train, real_eval = sgd.train_agents, sgd.evaluate_agents

    def train_spy(env, agents, intervals, episodes, nUEs):
        record["train"] = {"env_intervals": len(env.intervals), "intervals": len(intervals), "episodes": episodes}
        if train_result is not None:
            return train_result(nUEs)
        return real_train(env, agents, intervals, episodes, nUEs)

    def eval_spy(env, agents, nUEs, episode_rewards, online=True):
        record["eval"] = {"env_intervals": len(env.intervals), "online": online}
        return real_eval(env, agents, nUEs, episode_rewards, online=online)

    monkeypatch.setattr(sgd, "train_agents", train_spy)
    monkeypatch.setattr(sgd, "evaluate_agents", eval_spy)
    return record


def test_paper_schedule_trains_on_thinned_trace(scenario, tmp_path, monkeypatch):
    traces = make_traces(2, 2, 200)
    intervals = traces[0][0]["Time"].unique()
    record = _patch(monkeypatch, scenario)
    sgd.simulate_gti_dqn_handover(2, False, str(tmp_path), 2, INTERVAL, traces, intervals, scenario, 1000,
                                  {"Latency": 0.020}, 0.1, episodes=3, train_stride=10, online_eval=False)
    assert record["train"] == {"env_intervals": 20, "intervals": 20, "episodes": 3}
    assert record["eval"] == {"env_intervals": 200, "online": False}
    out = tmp_path / "results" / "DDQN"
    assert len(pd.read_csv(out / "rewards.csv")) == 3
    for f in ("ue-ideal/UE-1.csv", "gnb/GNB-1.csv", "ue-restricted/UE-1.csv", "scenario.csv", "scenario-score.txt"):
        assert (out / f).is_file(), f


def test_defaults_match_released_call(scenario, tmp_path, monkeypatch):
    params = inspect.signature(sgd.simulate_gti_dqn_handover).parameters
    for name, default in (("episodes", 900), ("train_stride", 1), ("online_eval", True)):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY and params[name].default == default
    traces = make_traces(2, 2, 200)
    intervals = traces[0][0]["Time"].unique()
    record = _patch(monkeypatch, scenario, train_result=lambda n: ([0.0], [0.0], [[] for _ in range(n)]))
    # Exactly the 11 positional arguments main.py passes.
    sgd.simulate_gti_dqn_handover(2, False, str(tmp_path), 2, INTERVAL, traces, intervals, scenario, 1000,
                                  {"Latency": 0.020}, 0.1)
    assert record["train"] == {"env_intervals": 200, "intervals": 200, "episodes": 900}
    assert record["eval"] == {"env_intervals": 200, "online": True}

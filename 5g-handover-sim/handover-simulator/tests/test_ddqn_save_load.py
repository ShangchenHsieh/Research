"""Saving and reloading DDQN agents (no TensorFlow: fake agents and nets)."""
import itertools
from pathlib import Path

import matplotlib
import numpy as np
import pytest

import simulator_gti_dqn as sgd
from test_ddqn_schedule import INTERVAL, FakeAgent, make_traces

matplotlib.use("Agg")


class RecordingNet:
    """Writes a placeholder file on save and records every save/load path."""

    def __init__(self, record: dict):
        self.record = record

    def save_weights(self, path):
        Path(path).write_text("fake weights")
        self.record.setdefault("saved", []).append(str(path))

    def load_weights(self, path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.record.setdefault("loaded", []).append(str(path))


class RecordingAgent(FakeAgent):
    def __init__(self, n_actions, agent_id, log, record, epsilon=0.9):
        super().__init__(n_actions, agent_id, log)
        self.epsilon, self.replay_counter = epsilon, 0
        self.policy_net, self.target_net = RecordingNet(record), RecordingNet(record)


def patch_agents(monkeypatch):
    """Replace DQNAgent with RecordingAgent; return (record, built agents)."""
    log, ids, record, built = [], itertools.count(), {}, []

    def factory(n_gnbs, n_states, epsilon=0.9):
        agent = RecordingAgent(n_gnbs, next(ids), log, record, epsilon)
        built.append(agent)
        return agent

    monkeypatch.setattr(sgd, "DQNAgent", factory)
    return record, built


def run(scenario, out, n_ues=2, **kw):
    traces = make_traces(n_ues, 2, 200)
    intervals = traces[0][0]["Time"].unique()
    sgd.simulate_gti_dqn_handover(n_ues, False, str(out), 2, INTERVAL, traces, intervals, scenario, 1000,
                                  {"Latency": 0.020}, 0.1, **kw)


def weight_files(folder: Path, n: int) -> set[str]:
    return {str(folder / f"agent_model_{k}.weights.h5") for k in range(n)} | \
           {str(folder / f"agent_target_model_{k}.weights.h5") for k in range(n)}


# ---- Task 1: save after online evaluation ----

def test_saves_after_online_evaluation(scenario, tmp_path, monkeypatch):
    record, _ = patch_agents(monkeypatch)
    run(scenario, tmp_path, episodes=2, train_stride=10, online_eval=True)
    trained = tmp_path / "results" / "DDQN" / "train_results"
    assert weight_files(trained, 2) | weight_files(trained / "after_eval", 2) == set(record["saved"])


def test_frozen_evaluation_saves_training_weights_only(scenario, tmp_path, monkeypatch):
    record, _ = patch_agents(monkeypatch)
    run(scenario, tmp_path, episodes=2, train_stride=10, online_eval=False)
    trained = tmp_path / "results" / "DDQN" / "train_results"
    assert set(record["saved"]) == weight_files(trained, 2)
    assert not (trained / "after_eval").exists()

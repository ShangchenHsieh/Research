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
        self.epsilon, self.initial_epsilon, self.replay_counter = epsilon, epsilon, 0
        self.episode_counter = 0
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


# ---- Task 2: load a saved model ----

def make_saved_model(folder: Path, n: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(n):
        (folder / f"agent_model_{k}.weights.h5").write_text("w")
        (folder / f"agent_target_model_{k}.weights.h5").write_text("w")
    return folder


def test_load_skips_training_frozen(scenario, tmp_path, monkeypatch):
    model = make_saved_model(tmp_path / "model", 2)
    record, built = patch_agents(monkeypatch)
    trained = []
    monkeypatch.setattr(sgd, "train_agents", lambda *a, **k: trained.append(1))
    run(scenario, tmp_path / "out", load_dir=str(model), online_eval=False)
    assert not trained
    assert set(record["loaded"]) == weight_files(model, 2)
    assert "saved" not in record  # nothing trained, frozen evaluation: nothing to save
    assert (tmp_path / "out" / "results" / "DDQN" / "ue-restricted" / "UE-1.csv").is_file()


def test_load_then_online_evaluation_saves_after_eval_only(scenario, tmp_path, monkeypatch):
    model = make_saved_model(tmp_path / "model", 2)
    record, built = patch_agents(monkeypatch)
    run(scenario, tmp_path / "out", load_dir=str(model), online_eval=True)
    assert all(a.initial_epsilon == 0.01 for a in built)  # released load branch
    after = tmp_path / "out" / "results" / "DDQN" / "train_results" / "after_eval"
    assert set(record["saved"]) == weight_files(after, 2)
    assert {p.read_text() for p in model.iterdir()} == {"w"}  # loaded files untouched


def test_load_fewer_ues_than_saved(scenario, tmp_path, monkeypatch):
    model = make_saved_model(tmp_path / "model", 3)
    record, _ = patch_agents(monkeypatch)
    run(scenario, tmp_path / "out", n_ues=2, load_dir=str(model), online_eval=False)
    assert set(record["loaded"]) == weight_files(model, 2)


def test_load_missing_file_raises(scenario, tmp_path, monkeypatch):
    model = make_saved_model(tmp_path / "model", 1)
    patch_agents(monkeypatch)
    with pytest.raises(FileNotFoundError, match="agent_model_1.weights.h5"):
        run(scenario, tmp_path / "out", n_ues=2, load_dir=str(model), online_eval=False)


# ---- Task 3: full agent state (epsilon, replay counter, replay memory) ----

def test_agent_state_roundtrip(tmp_path):
    record, rng = {}, np.random.default_rng(0)
    agents = [RecordingAgent(8, k, [], record) for k in range(2)]
    for agent in agents:
        agent.epsilon, agent.replay_counter, agent.episode_counter = 0.3, 7, 23
        for j in range(5):
            agent.memory.append((rng.random(5).astype(np.float32), j % 8, float(rng.uniform(-1, 1)),
                                 rng.random(5).astype(np.float32), j == 4))
    sgd.save_agents(agents, str(tmp_path))
    fresh = [RecordingAgent(8, k, [], record, epsilon=0.01) for k in range(2)]
    sgd.load_agents(fresh, str(tmp_path))
    for a, b in zip(agents, fresh):
        assert (b.epsilon, b.replay_counter, b.episode_counter) == (0.3, 7, 23)
        assert len(b.memory) == len(a.memory)
        for (s, act, r, s2, d), (s_b, act_b, r_b, s2_b, d_b) in zip(a.memory, b.memory):
            assert np.array_equal(s, s_b) and s_b.dtype == np.float32 and np.array_equal(s2, s2_b)
            assert (act, r, d) == (act_b, r_b, d_b)


def test_agent_state_roundtrip_empty_memory(tmp_path):
    record = {}
    sgd.save_agents([RecordingAgent(8, 0, [], record)], str(tmp_path))
    fresh = RecordingAgent(8, 0, [], record, epsilon=0.01)
    sgd.load_agents([fresh], str(tmp_path))
    assert fresh.memory == [] and fresh.epsilon == 0.9


def test_load_without_state_file_keeps_released_defaults(tmp_path, capsys):
    model = make_saved_model(tmp_path / "model", 1)  # weights only, as the released code saves
    fresh = RecordingAgent(8, 0, [], {}, epsilon=0.01)
    sgd.load_agents([fresh], str(model))
    assert fresh.epsilon == 0.01 and fresh.memory == [] and fresh.replay_counter == 0
    assert "no agent_state" in capsys.readouterr().out


def test_load_state_file_without_episode_counter_keeps_zero(tmp_path):
    # agent_state files written before the per-episode schedule have no episode_counter.
    record = {}
    sgd.save_agents([RecordingAgent(8, 0, [], record)], str(tmp_path))
    path = tmp_path / "agent_state_0.npz"
    old = {k: v for k, v in np.load(path).items() if k != "episode_counter"}
    np.savez(path, **old)
    fresh = RecordingAgent(8, 0, [], record, epsilon=0.01)
    sgd.load_agents([fresh], str(tmp_path))
    assert fresh.episode_counter == 0 and fresh.epsilon == 0.9

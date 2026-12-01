# DDQN issues in 5g-handover-sim (2026-11-04)

Scope: the multi-agent DDQN in `5g-handover-sim/handover-simulator/src/`
(`dqn.py`, `simulator_gti_dqn.py`, `environment.py`) on `main`, compared with
Rúa-Estévez et al., "Intelligent Handover Solutions for Heterogeneous B5G Cellular
Networks: Proposals and Full-Stack Evaluation," IEEE OJCOMS, vol. 7, 2026.

Tags: **[paper]** stated in the paper, **[code]** checked in the repo,
**[data]** checked on the dataset, **[ours]** our inference.

## Summary

| # | Issue | Severity | Source |
|---|---|---|---|
| 1 | The RSRP quantization is broken. Each RSRP feature has 2 values, not 5. | High | [code], [data] |
| 2 | The code is DQN with a target network, not Double DQN. | Medium | [code], [paper] |
| 3 | The agents train on a subsample of the test trace and keep learning during the test. | High (methodology) | [paper], [code] |
| 4 | Minor: ε decay unit, hard-coded `train = 1`, comment does not match code. | Low | [code], [paper] |

---

## 1. The RSRP quantization is broken

**Location:** `environment.py:182-193` (`Environment.get_observation`)

```python
if observation_list[i] < -60:      # line 184
    observation_list[i] = 0
elif observation_list[i] < -80:    # never true: already caught by < -60
    observation_list[i] = 1
elif observation_list[i] < -100:   # never true
    observation_list[i] = 2
elif observation_list[i] < -120:   # never true
    observation_list[i] = 3
else:
    observation_list[i] = 4
```

**Problem [code]:**
- The code checks the thresholds from the highest to the lowest with `<`.
- The first branch (`< -60`) catches every value below −60 dBm.
- Result: RSRP < −60 dBm gives 0. RSRP ≥ −60 dBm gives 4. Levels 1, 2, and 3 never occur.
- A missing measurement (`-inf`, `environment.py:124`, `:155`) also gives 0. The agent cannot tell "no signal" from "−61 dBm".

**Effect on the data [data]:**
- Dataset: `dataset-5g-hetnet-handover-evaluation/dataset/*/*/traces.csv`.
- 1,599,852 finite RSRP samples. Range: −114.5 dBm to −15.5 dBm.
- 48.7% of samples are below −60 dBm.
- So each of the 8 RSRP inputs is in practice one binary threshold at −60 dBm. The agent cannot tell −65 dBm from −110 dBm.

**Intended mapping: not known.**
- The code comment (line 182) is not consistent with itself. For example, "1 if −60 < RSRP < −80" describes an empty range.
- The paper gives the mapping in Table 9 [paper, §V-A, p. 13]. Table 9 is an image, and it was not checked in this session.
- A likely intent [ours, guess]: 0 for > −60, 1 for −80 to −60, 2 for −100 to −80, 3 for −120 to −100, 4 for < −120.

**Action:**
1. Read Table 9 in the PDF.
2. Fix the order of the branches to match Table 9.
3. Add a unit test for each bin edge.
4. Rerun the DDQN. Results before and after the fix are not comparable.

**Check the occupation binning too.** It is at `environment.py:199-208`. It uses increasing thresholds, so its order looks correct [code]. Compare it with Table 10.

---

## 2. The code is DQN with a target network, not Double DQN

**Location:** `dqn.py:102-107` (`DQNAgent.get_target_q_value`)

```python
q_value = np.amax(self.target_net.predict(next_state, verbose=0))
q_max = reward + self.gamma * q_value
```

**Code target [code]:**

  y = r + γ · max_a′ Q(s′, a′; θ⁻)

This is the DQN target with a target network (Mnih et al., *Nature*, 2015).

**Double DQN target** (van Hasselt et al., AAAI 2016):

  y = r + γ · Q(s′, argmax_a′ Q(s′, a′; θ); θ⁻)

In Double DQN, the policy network (θ) selects a′ and the target network (θ⁻) gives its value. The code never uses the policy network for s′.

**What the documentation says:**
- The paper says DDQN reduces "the overestimation bias … by using two different neural networks: one for estimating the Q-value and another for selecting the action" [paper, §IV-A, p. 9].
- `5g-handover-sim/docs/algorithms.md:122` and `:166-168` give the Double DQN formula [code].
- The released code does not do this.

**Action:**
- Option A: implement the Double DQN target.
- Option B: call the method "DQN with target network" in our writing.
- In both cases, state the change as a deviation from the released code.

**What the code implements [code]:** an independent-learner multi-agent DQN. Each UE has its own
DQN agent with experience replay and a hard-updated target network (Mnih et al., 2015). The agents share no
parameters, no messages, and no critic.

**Upstream source:** `dqn.py:11` cites a Packt example
(`PacktPublishing/Advanced-Deep-Learning-with-Keras/.../dqn-cartpole-9.6.1.py`). On 2026-11-04 that URL and
that repository returned HTTP 404. We could not check whether the upstream file had a Double DQN option.

**Other notes on `dqn.py` [code]:**
- `self.learning_rate = 0.01` (line 26) is never used. `Adam()` runs with the Keras default of 1e-3.
- `replay()` calls `predict()` once per sample in a Python loop (lines 66-84). This is the cause of the slow training. See `experiments/2026-11-01/README.md`.

---

## 3. Training and test use the same trace, and learning continues during the test

**What the paper says [paper, §IV-A, p. 10; §V-A, p. 13-14]:**
- Offline stage: 900 episodes on "a reduced 100-fold sample of the original scenario … the first interval from each consecutive group of 100 intervals."
- Online stage: "performed during the execution of the simulation in real time."

**What the code does [code]:**
- `simulator_gti_dqn.py:53`: offline stage, 900 episodes.
- `simulator_gti_dqn.py:170-221`: evaluation pass over the full trace. During this pass:
  - ε is not reset. It stays at about 0.01.
  - `replay(100)` runs every 100 intervals (lines 211-212). That is about 100 gradient updates during the evaluation [ours, from 10,000 intervals / 100].
  - The target network sync continues.

**Problem [ours]:**
- The training trace is a subsample of the evaluation trace. The UE positions, the RSRP, and the throughput come from the same mobility realization.
- The weights change during the evaluation.
- So the reported DDQN metrics are not held-out performance. They mix memorization of the trace with in-test learning.
- This adds to the open weakness "the DDQN is trained and evaluated on the same traces" (see `CLAUDE.md`).

**Proposed evaluation [ours]:**

| Variant | Weights during test | ε | Test trace |
|---|---|---|---|
| Frozen | No updates (no `replay`) | 0 | Different mobility seed or realization |
| Online adaptation | Updates as in the paper | as trained | Different mobility seed or realization |
| Paper protocol (reference only) | Updates | as trained | Same trace |

Report all variants over several seeds with confidence intervals.

---

## 4. Minor issues

- **ε decay unit.**
  - Code: ε decays once per `replay()` call (`dqn.py:91-92`) [code].
  - Paper: ε decays once per episode (see `experiments/2026-11-03/README.md`).
  - With the released loop, ε reaches 0.01 after about 898 replay calls [ours: 0.9 · 0.995ⁿ ≤ 0.01 gives n ≥ 898].
- **`train = 1` is hard-coded** (`simulator_gti_dqn.py:45`). The branch that loads saved weights (lines 162-169) never runs [code]. The branch `feat/ddqn-save-load` addresses save and load. It is not merged.
- **`done` is always `False` in training** (`simulator_gti_dqn.py:88`). The last transition of each episode bootstraps from the next state [code]. Effect: small, because γ = 0.9 and episodes are long.
- **No handover cost in the reward.** The reward is throughput / 3.85e8, or −1 (`environment.py:288-318`) [code]. The agent can switch gNB every 0.1 s at no cost. This is already a known weakness.

---

## Reproduce the RSRP statistic

```bash
cd dataset-5g-hetnet-handover-evaluation/dataset
python3 -I - <<'EOF'
import csv, glob, math
vals = []
for f in glob.glob('*/*/traces.csv'):
    with open(f) as fh:
        for row in csv.DictReader(fh):
            try:
                v = float(row['Rsrp'])
                if math.isfinite(v):
                    vals.append(v)
            except ValueError:
                pass
print(len(vals), min(vals), max(vals), sum(v < -60 for v in vals) / len(vals))
EOF
```

Output on 2026-11-04: `1599852 -114.515 -15.4708 0.4867…`

## Open

- Read Tables 6, 8, 9, and 10 in the paper PDF. They are images. Poppler is not installed, so the PDF pages could not be rendered in this session.
- Decide between implementing Double DQN and renaming the method (Issue 2).
- Fix the RSRP binning, then rerun the DDQN (Issue 1).

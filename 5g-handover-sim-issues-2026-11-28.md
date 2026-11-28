# 5g-handover-sim issues: DDQN and handover cost (2026-11-28)

Scope:
- The multi-agent DDQN in `5g-handover-sim/handover-simulator/src/` (`dqn.py`,
  `simulator_gti_dqn.py`, `environment.py`).
- The handover penalty that all five algorithms share (A3, CHO, SBGH, ideal-SBGH, DDQN).

Reference paper: Rúa-Estévez et al., "Intelligent Handover Solutions for Heterogeneous B5G
Cellular Networks: Proposals and Full-Stack Evaluation," IEEE OJCOMS, vol. 7, 2026,
DOI 10.1109/OJCOMS.2025.3649168.

Code state: `main` at `3b9d305`. This includes the merge `9d01d26` (baseline fixes plus the
DDQN runtime, schedule, and save/load line). This note replaces `ddqn-issues-2026-11-04.md`.
Issues 1–3 keep their old numbers. Old issue 4 (minor) is now issue 8.

**Update 2026-11-28 (later):** branch `fix/sim-issues-2026-11-28` fixes or adds options for issues 1, 3–8.
Issue 2 is kept as released (decision: same architecture as the paper). Details, tests and smoke tests:
`experiments/2026-11-28/README.md`. The "Status" column below gives the state after that branch.

Tags: **[paper]** stated in the paper, **[code]** checked in the repo, **[data]** checked on
the dataset or outputs, **[ours]** our inference.

## Summary

| # | Issue | Affects | Severity | Status (after `fix/sim-issues-2026-11-28`) | Source |
|---|---|---|---|---|---|
| 1 | The RSRP quantization is broken. Each RSRP feature has 2 values, not 5. | DDQN | High | **Fixed** (Table 9 bins, also Table 10 for occupation) | [code], [data] |
| 2 | The code is DQN with a target network, not Double DQN. | DDQN | Medium | Kept as released (decision) | [code], [paper] |
| 3 | Training uses a subsample of the test trace. Learning continues during the test by default. | DDQN | High (methodology) | Code ready (`--train-trace`, frozen test). Held-out data still missing (needs ns-3 runs). | [paper], [code] |
| 4 | The handover penalty changes only latency. Throughput and packet loss do not change. | All | High | Option `--hoCost interruption` (default: released) | [code] |
| 5 | The penalty adds +20 ms to a per-row mean latency. This is probably too high for the latency metric. | All | Low–Medium | Option: buffered-packet latency with `--hoCost interruption` | [code], [ours] |
| 6 | No decision input includes the handover cost. Handover is free for every policy. | All | High | DDQN reward uses the penalized row (effective with `interruption`) | [code] |
| 7 | The DDQN can hand over at every 0.1 s step. In the test traces, 69–82% of its handovers are ping-pong. | DDQN | High | Option `min_stay`; handover metrics for all algorithms. Rerun needed. | [code], [data] |
| 8 | Minor items: ε decay unit, `done` always `False`, a comment that does not match the code, unused code. | DDQN | Low | **Fixed** (ε and sync per episode, lr 0.01, terminal transition, dead code) | [code], [paper] |

Groups:
- **DDQN learning:** issues 1, 2, 3.
- **Handover cost model:** issues 4, 5, 6.
- **DDQN behavior:** issue 7. Issue 6 is the main cause of issue 7 (see "How the issues interact").

---

## 1. The RSRP quantization is broken

**Location:** `environment.py:182-193` (`Environment.get_observation`). Unchanged since 2026-11-04.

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
- A missing measurement (`-inf`, `environment.py:124`, `:155`) also gives 0. The agent cannot
  tell "no signal" from "−61 dBm".

**Effect on the data [data]:**
- Dataset: `dataset-5g-hetnet-handover-evaluation/dataset/*/*/traces.csv`.
- 1,599,852 finite RSRP samples. Range: −114.5 dBm to −15.5 dBm.
- 48.7% of the samples are below −60 dBm.
- So each of the 8 RSRP inputs is in practice one binary threshold at −60 dBm. The agent cannot
  tell −65 dBm from −110 dBm.

**Intended mapping (resolved 2026-11-28):** Table 9 [paper, p. 14]: > −60 → 0, (−80, −60] → 0.25,
(−100, −80] → 0.5, (−120, −100] → 0.75, ≤ −120 → 1 (the table prints "≥ −120" in the last row, a typo).
Table 10: 0 → 0, (0, 0.5] → 0.25, (0.5, 0.75] → 0.5, (0.75, 1) → 0.75, ≥ 1 → 1. Implemented in
`quantize_rsrp` / `quantize_occupation`. The notes below are the state before the fix.

**Intended mapping (before 2026-11-28): not known.**
- The code comment (line 182) is not consistent with itself. For example, "1 if −60 < RSRP < −80"
  describes an empty range.
- The paper gives the mapping in Table 9 [paper, §V-A, p. 13]. Table 9 is vector graphics.
  It has not been read yet (see "Open").
- A likely intent [ours, guess]: 0 for > −60, 1 for −80 to −60, 2 for −100 to −80, 3 for −120 to
  −100, 4 for < −120.

**Action:**
1. Read Table 9 in the PDF.
2. Fix the order of the branches to match Table 9.
3. Add a unit test for each bin edge.
4. Rerun the DDQN. Results before and after the fix are not comparable.

**Also check the occupation binning.** It is at `environment.py:199-208`. It uses increasing
thresholds, so its order looks correct [code]. Compare it with Table 10.

---

## 2. The code is DQN with a target network, not Double DQN

**Location:** `dqn.py:66-76` (`DQNAgent._replay_targets`, line 75). The batched replay from the
`9d01d26` merge moved the target computation here. It did not change the target. The old method
`get_target_q_value` (`dqn.py:97-99`) is now unused [code].

```python
q_next = self._q(self.target_net, next_states)                       # line 70
...
q_values[k][action] = reward + self.gamma * np.amax(q_next[k])       # line 75
```

**Code target [code]:**

  y = r + γ · max_a′ Q(s′, a′; θ⁻)

This is the DQN target with a target network (Mnih et al., *Nature*, 2015).

**Double DQN target** (van Hasselt et al., AAAI 2016):

  y = r + γ · Q(s′, argmax_a′ Q(s′, a′; θ); θ⁻)

In Double DQN, the policy network (θ) selects a′, and the target network (θ⁻) gives its value.
The code never uses the policy network for s′.

**What the documentation says:**
- The paper says DDQN reduces "the overestimation bias … by using two different neural networks:
  one for estimating the Q-value and another for selecting the action" [paper, §IV-A, p. 9].
- `5g-handover-sim/docs/algorithms.md:122` and `:166-168` give the Double DQN formula [code].
- The released code does not do this.

**Action:**
- Option A: implement the Double DQN target.
- Option B: call the method "DQN with target network" in our writing.
- In both cases, state the change as a deviation from the released code.

**What the code implements [code]:** an independent-learner multi-agent DQN. Each UE has its own
DQN agent with experience replay and a hard-updated target network (`sync_rate = 10` replay calls,
`dqn.py:25`). The agents share no parameters, no messages, and no critic.

**Upstream source:** `dqn.py:11` cites a Packt example
(`PacktPublishing/Advanced-Deep-Learning-with-Keras/.../dqn-cartpole-9.6.1.py`). On 2026-11-04,
that URL and that repository returned HTTP 404.

**Other notes on `dqn.py` [code]:**
- `self.learning_rate = 0.01` (line 26) is never used. `Adam()` (line 41) runs with the Keras
  default of 1e-3.
- Slow training: **fixed**. `replay()` now uses one batched call per network (`dqn.py:59-76`).
  It does not call `predict()` once per sample.

---

## 3. Training and test use the same trace, and learning continues during the test

**What the paper says [paper, §IV-A, p. 10; §V-A, p. 13-14]:**
- Offline stage: 900 episodes on "a reduced 100-fold sample of the original scenario … the first
  interval from each consecutive group of 100 intervals."
- Online stage: "performed during the execution of the simulation in real time."

**What the code does now [code]:**
- `simulate_gti_dqn_handover(..., episodes=900, train_stride=1, online_eval=True, load_dir=None)`
  (`simulator_gti_dqn.py:236-237`).
- The training environment is `thin_dataframes(simDataframes, train_stride)` (line 268). This is a
  subsample of the **same** trace that the test uses.
- `evaluate_agents(online=True)` is the default (lines 115-171). The agents keep `remember()` and
  `replay(100)` during the test. ε is not reset (about 0.01).
- `evaluate_agents(online=False)` is **new since 2026-11-04**. It sets ε = 0 and does no
  `remember()` and no `replay()` (lines 123-125).

**Problem [ours]:**
- The UE positions, RSRP, and throughput in training come from the same mobility realization as
  the test.
- With the default `online_eval=True`, the weights change during the test.
- So the reported DDQN metrics are not held-out performance. They mix memorization of the trace
  with in-test learning.
- The frozen option fixes the second point only. A test on a different mobility realization is
  still not possible.
- **The time step changes between training and test [ours].** With `train_stride` 100, one
  training step covers 100 trace intervals (10 s). One test step is 0.1 s. With γ = 0.9, the
  effective horizon 1/(1−γ) = 10 decisions is about 100 s in training but about 1 s in the test.
  The training environment still uses `interval_duration` = 0.1 s (`simulator_gti_dqn.py:268`), so
  it applies the penalty to one row, which now stands for 10 s of trace [code]. The test therefore runs
  the policy at a decision rate it was not trained for. This is relevant to issue 7.
- Per-UE agents rule out a held-out-UE split unless the agents share parameters. So held-out ns-3
  mobility seeds are the right split [ours].

**Proposed evaluation [ours]:**

| Variant | Weights during test | ε | Test trace | Available now? |
|---|---|---|---|---|
| Frozen | No updates | 0 | Different mobility seed or realization | Frozen yes. Held-out trace no. |
| Online adaptation | Updates as in the paper | as trained | Different mobility seed or realization | Held-out trace no |
| Paper protocol (reference only) | Updates | as trained | Same trace | Yes (default) |

Report all variants over several seeds with confidence intervals.

---

## 4. The handover penalty changes only latency

**Parameters [code]:**

| Parameter | Value | Where | Meaning in the code |
|---|---|---|---|
| `penalty_dict["Latency"]` | 0.020 s | `main.py:223`, `train_ddqn.py:38` | Amount added to the latency metric |
| `penalty_time` (= `HOInterval`) | 0.1 s | `main.py:216` | How long the penalty lasts |
| `interval` (replay step) | 0.1 s | trace parameters | Length of one row |

**Mechanism [code]:**
1. A handover occurs. The simulator sets a timer to `penalty_time` (0.1 s).
2. While the timer is > 0, `apply_penalty()` (`utils.py:45-67`) adds 20 ms to `LatencySum` in the
   new cell's row. The DDQN does the same in `environment.py:378-396`.
3. The timer decreases by 0.1 s, so the penalty lasts exactly one row.

Call sites: A3 `simulator_3gpp.py:161-197`; CHO `simulator_3gpp_rel16.py:294-314`;
SBGH and ideal-SBGH `simulator_sbgh.py:195-207`; DDQN `environment.py:378-396`.

**What does not change [code]:** throughput, packet loss, jitter. The fix commit `69e670d`
(2026-11-13) confirms this: decisions, throughput, packet loss, and scores were identical before
and after the fix. Only latency changed.

**The penalty does not block a new handover [code]:**

| Algorithm | Blocking after a handover? | What limits the next handover |
|---|---|---|
| A3 | No. The code resets `handover_started` in the same step that it applies the penalty. | A new A3 entry plus TTT (0.1 s), so at least about 2 steps |
| CHO | No. Same pattern as A3. | The CHO conditions plus TTT |
| SBGH, ideal-SBGH | No. The penalty timer only adds latency. | Its own decision timer (`HANDOVER_INTERVAL`) |
| DDQN | No | Nothing (see issue 7) |

**What the paper says [paper, §III-A, Eqs. (1)–(3), p. 6]:**
- A timer `T_i(t)` is set to `t_handover` and decreases by `t_int` at each interval.
- The degraded metric is `x_degraded,i(t) = x_i,t + x_degradation · H_i(t)`.
- "This degradation can be applied to any relevant metric, such as throughput, latency, jitter, or
  packet loss." The release applies it to latency only.
- No citation for the 20 ms value was found in the text that could be extracted. The values in
  Table 6 have not been read yet (see "Open").

**Is 20 ms realistic? [ours]**
- **The value is plausible.** Reference points:
  - ITU-R M.2134 (IMT-Advanced): about 27.5 ms intra-frequency, 40 ms inter-frequency in one band,
    60 ms across bands. *From memory, not checked against the report.*
  - ITU-R M.2410 (IMT-2020) and 3GPP TR 38.913: 0 ms target. Rel-16 DAPS and make-before-break
    come close to it. *From memory, not checked.*
  - 3GPP TS 38.133 handover interruption bound: `T_processing` (up to 20 ms) + `T_IU` (wait for
    the first PRACH occasion) + `T_Δ` + `T_margin` (up to 2 ms). *Seen only in RAN4 draft change
    requests, not in the released clause.*
  - So for a break-before-make handover to a known cell, 20 ms is a reasonable lower bound.
    A realistic range is about 20–60 ms.
- **The model is not realistic.** In a real handover, the UE gets no data for 20–60 ms. In a
  100 ms row, a 20 ms gap should remove about 20% of the row's throughput, or cause loss if there
  is no data forwarding. The code keeps the full throughput.

---

## 5. The latency arithmetic is questionable

**Facts [code], [data]:** `LatencySum` is a per-row mean packet latency, despite its name (see the
HetNet dataset provenance check). The penalty adds 20 ms to that mean.

**Problem [ours]:**
- Suppose the gNB buffers packets during a 20 ms gap.
- Only the packets that arrive in the gap (about 20% of the row) wait. On average, each waits about
  10 ms.
- That raises the row mean by about 2 ms plus the queue-drain time, not by 20 ms.
- So the code probably overstates latency and understates throughput loss (issue 4).

This is a detail of the reported metric. It is less important than issues 4, 6, and 7.

---

## 6. No decision input includes the handover cost

**Facts [code]:**

| Algorithm | Decision input | Includes latency or the penalty? |
|---|---|---|
| A3, CHO | RSRP | No |
| SBGH, ideal-SBGH | Score (RSRP factor, occupation) | No |
| DDQN | Reward = throughput / 3.85e8, scaled by occupation, or −1 (`environment.py:288-319`) | No |

**Problem [ours]:**
- The penalty cannot change any decision. It appears only in the reported latency.
- The 2026-11-13 fix made the latency comparison fair: every algorithm now pays the penalty.
  But handover is still free in every policy's objective.
- This is the "handover cost is close to zero" weakness in `CLAUDE.md` and `reviews/`.

---

## 7. The DDQN hands over at almost every step

**Facts [code]:**
- The DDQN acts every 0.1 s on current data. It has no TTT, no minimum stay time, and no
  measurement delay.
- For comparison: A3 needs TTT (100 ms, or 200 ms for FR2 in the paper). SBGH decides every 10 s
  and uses delayed measurements.

**Data [data]:** run `experiments/2026-11-03/outputs/ddqn-paper-schedule/` (seed 0, 900
episodes, `train_stride` 100, online test, 1,000 s per UE). Test-phase traces:
`results/DDQN/ue-ideal/UE-*.csv`. Definitions:
- **Handover:** the `GNodeB` value changes between two rows. The count matches the simulator's own
  `Handovers` counter (for example, 2,191 for nUE-01 UE-0).
- **Ping-pong:** A → B → A, with a stay on B shorter than 1 s. We chose this 1 s window.
- **Dwell time:** time on one cell between two handovers.

| UEs | Handovers | Per UE per minute | Ping-pong (share of handovers) | Median dwell | 10th-pct dwell |
|---|---|---|---|---|---|
| 1 | 2,191 | 131.5 | 1,788 (82%) | 0.1 s | 0.1 s |
| 5 | 9,619 | 115.4 | 7,521 (78%) | 0.1 s | 0.1 s |
| 10 | 15,684 | 94.1 | 11,572 (74%) | 0.1 s | 0.1 s |
| 20 | 12,952 | 38.9 | 8,933 (69%) | 0.1 s | 0.1 s |

Reference: A3 made 25 handovers for 2 UEs × 1,000 s in the 2026-11-13 smoke test, which is about
0.75 per UE per minute. The DDQN hands over roughly 50–175 times more often. This is a different
run with a different number of UEs, so the ratio is approximate.

**Exploration does not explain it [ours, estimate]:**
- During the online test, ε is about 0.01 (`epsilon_min`, `dqn.py:23`).
- A random action picks one of 8 gNBs. It differs from the current gNB with probability 7/8.
- Upper bound: 0.01 × 7/8 × 10,000 steps ≈ 88 random switches per UE, plus about 88 returns,
  ≈ 175 handovers.
- Observed: 2,191 for one UE. So exploration explains at most about 8%.

**Problem [ours]:**
- At 130 handovers per minute and 20–60 ms of interruption each, a real UE would lose about 2–4 s
  of service per minute. Signaling and RACH load would also be very high.
- The comparison gives the DDQN a faster and better-informed controller than the baselines. This is
  a fairness problem, separate from the cost problem.

**Caveats:**
- One seed.
- The test uses the training trace (issue 3), with online learning.
- The run has the RSRP bug (issue 1).
- The run is from before the 2026-11-13 fixes. Those fixes did not change the DDQN code path
  (`experiments/2026-11-13/README.md`, "Effect on the DDQN: none"). Not rerun to confirm.
- We have not yet checked which cell pairs cause the ping-pong. For example, they could be sectors
  of the same macro site.

---

## 8. Minor issues

| Item | Status | Details |
|---|---|---|
| ε decay unit | Open | Code: ε decays once per `replay()` call (`dqn.py:85-87`). Paper: once per episode (see `experiments/2026-11-03/README.md`). ε reaches 0.01 after about 898 replay calls [ours: 0.9 · 0.995ⁿ ≤ 0.01 gives n ≥ 898]. |
| `done` is always `False` in training | Open | `simulator_gti_dqn.py:94`. The last transition of each episode bootstraps from the next state. The effect is small, because γ = 0.9 and episodes are long. |
| RSRP comment does not match the code | Open | `environment.py:182` (see issue 1). |
| `learning_rate` unused, `get_target_q_value` unused | Open | `dqn.py:26`, `dqn.py:97-99`. |
| `train = 1` hard-coded | **Fixed** | Now `train = load_dir is None` (`simulator_gti_dqn.py:277`). Save and load merged in `9d01d26`. |
| Slow `replay()` | **Fixed** | Batched targets (`dqn.py:59-76`). |

---

## How the issues interact [ours]

- **Issue 6 → issue 7.** The reward does not include a handover cost, so the agent has no reason to
  stay on a cell. Where several cells give almost the same throughput, the agent switches freely.
- **Issue 1 may make issue 7 worse (hypothesis).** With binary RSRP inputs, many cells look the
  same to the agent. More near-ties in Q-values can cause more switching. Test: rerun after the
  issue 1 fix and compare the handover rate.
- **Issues 4 + 6 fix part of issue 7.** A throughput cost in the reward gives the agent a reason to
  stay. The fairness part of issue 7 (no TTT, no measurement delay) still needs its own rule.
- **Issue 3 affects all DDQN numbers,** including the issue 7 table.

## Plan [ours]

Tier 1 (the evaluation is not valid without these):
1. Add handover rate, ping-pong rate, and dwell time to the outputs of all five algorithms.
2. Fix issue 1 (RSRP bins). Add bin-edge tests.
3. Add a throughput-based interruption cost for all algorithms (issues 4, 5):
   - Scale the handover row's throughput by `(1 − T_int / t_int)`, where `t_int` = 0.1 s.
   - Optionally, add packet loss when there is no data forwarding.
   - Replace the +20 ms on the row mean with the latency of the buffered packets only.
4. Use the throughput after the penalty in the DDQN reward (issue 6).
5. Add a held-out mobility realization for the DDQN test. Use the frozen variant as the main
   result (issue 3).

Tier 2:
6. Add a minimum stay time for the DDQN (for example, ≥ TTT), or a decision period that matches the
   baselines. Run ablations with and without it (issue 7).
7. Sweep `T_int` ∈ {0, 20, 50, 100} ms, with several seeds and confidence intervals.
8. Decide on issue 2: implement Double DQN, or rename the method.

Tier 3:
9. Fix the minor items in issue 8.

## Open

- ~~Read Tables 6, 8, 9, and 10~~: done 2026-11-28 (pages rendered with PyMuPDF). Table 6 lists the
  DDQN values used in `experiments/2026-11-28` (lr 0.01, ε decay per episode, sync 10 episodes).
  Table 6 gives no source for the 20 ms latency penalty value (it is not listed there).
- Check the ITU-R M.2134, ITU-R M.2410, TR 38.913, and TS 38.133 numbers in issue 4 against the
  documents before citing them.
- Find which cell pairs cause the DDQN ping-pong (issue 7).
- Decide between implementing Double DQN and renaming the method (issue 2).

---

## Reproduce

### RSRP statistic (issue 1)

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

### DDQN handover statistics (issue 7)

Save as `ho_stats.py`. Run from `experiments/` with the argument
`2026-11-03/outputs/ddqn-paper-schedule`. It needs pandas, for example:
`uvx --with pandas python -I ho_stats.py 2026-11-03/outputs/ddqn-paper-schedule`.

```python
"""Handover count, ping-pong and dwell time from DDQN test traces (ue-ideal/UE-*.csv)."""
import sys
from pathlib import Path
import pandas as pd

PP_WINDOW = 1.0  # s: A->B->A with time on B < PP_WINDOW counts as ping-pong
for run in sorted(Path(sys.argv[1]).glob("nUE-*")):
    files = sorted((run / "results/DDQN/ue-ideal").glob("UE-*.csv"))
    if not files:
        continue
    ho = pp = 0; dwells = []; dur = 0.0
    for f in files:
        d = pd.read_csv(f, usecols=["Time", "GNodeB"])
        g = d["GNodeB"].to_numpy(); t = d["Time"].to_numpy()
        dur += t[-1] - t[0] + 0.1
        ch = [i for i in range(1, len(g)) if g[i] != g[i - 1]]
        ho += len(ch)
        starts = [0] + ch; ends = ch + [len(g)]
        seg = [(g[s], (e - s) * 0.1) for s, e in zip(starts, ends)]
        dwells += [s[1] for s in seg[1:-1]]
        pp += sum(1 for k in range(1, len(seg) - 1)
                  if seg[k - 1][0] == seg[k + 1][0] and seg[k][1] < PP_WINDOW)
    s = pd.Series(dwells)
    print(f"{run.name}: UEs={len(files)} HO={ho} HO/UE/min={ho/dur*60:.1f} "
          f"pingpong={pp} ({pp/max(ho,1):.0%}) dwell median={s.median():.1f}s p10={s.quantile(.1):.1f}s")
```

Output on 2026-11-28: see the table in issue 7.

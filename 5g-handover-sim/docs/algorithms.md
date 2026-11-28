# Handover Algorithms

This document describes the four handover algorithms implemented in the simulator. All algorithms share the same input (ns-3 traces loaded as `simDataframes[ue][gnb]`) and produce a per-algorithm `results.csv` file.

---

## 1. 3GPP Rel.15 A3 Event-Triggered Handover

**Module:** `simulator_3gpp.py`  
**Results folder:** `results/3GPP_A3/`

### Description

Implements the standard handover procedure defined in 3GPP TS 36.331 / TS 38.331, based on the **A3 measurement event**: a handover is prepared when a neighbouring cell's signal becomes stronger than the serving cell by more than a configurable margin, and that condition holds for the Time-To-Trigger (TTT) duration.

### Decision rule

An A3 event fires when:

$$\text{RSRP}_\text{neighbour} - \text{RSRP}_\text{serving} > \text{Hys} + \text{A3Offset}$$

The event must remain true for the entire TTT window before a handover is executed.

### Key parameters

| Parameter | CLI flag | Default | Description |
|-----------|----------|---------|-------------|
| Hysteresis | `--Hys` | `5.0 dBm` | Prevents ping-pong handovers |
| A3 Offset | `--A3Offset` | `3.0 dBm` | Additional offset applied to the event condition |
| Time-To-Trigger | `--ttt` | `0.1 s` | Duration the condition must hold before triggering |
| Measurement interval | `--NrMeasureInt` | `0.1 s` | How often the RSRP is evaluated |
| Handover interval | `--HOInterval` | `0.1 s` | Minimum time between consecutive handovers |

### Handover penalty

After each handover, a short service interruption is modelled by degrading the `Latency` column of the new serving cell by `penalty_dict["Latency"]` (default 20 ms) for one `penalty_time` period.

`main.py --hoCost interruption --hoInterruption T` (and `train_ddqn.py --ho-cost interruption`) selects a second model for all algorithms: the UE receives no data for `T` seconds after each handover (`penalty_time = T`). In a row of length Δ with gap share c = min(T, Δ)/Δ, `Throughput`, `RxBytesDiff` and `RxPacketsDiff` are scaled by (1 − c); the packets that arrived during the gap were buffered, so the row mean latency increases by c · cΔ/2 (2 ms for T = 20 ms, Δ = 100 ms). The DDQN reward uses the penalized throughput. The default (`latency`) keeps the released model.

---

## 2. 3GPP Rel.16 Conditional Handover (CHO)

**Module:** `simulator_3gpp_rel16.py`  
**Results folder:** `results/3GPP_CHO/`

### Description

Implements the **Conditional Handover** mechanism introduced in 3GPP Release 16. In CHO, the UE prepares a set of candidate cells in advance (handover command is buffered), and the actual handover execution is triggered only when a radio condition is satisfied — decoupling preparation from execution.

This reduces handover interruption time because the UE does not need to wait for an explicit command from the source base station when conditions deteriorate rapidly (e.g., at cell edge).

### Differences from Rel.15 A3

| Aspect | 3GPP Rel.15 | 3GPP Rel.16 CHO |
|--------|------------|-----------------|
| Preparation | On trigger | Proactive (ahead of time) |
| Execution | Immediately after trigger | When execution condition is met |
| Robustness to sudden signal drops | Lower | Higher |

### Parameters

Shares the same hysteresis, A3 offset, TTT, and penalty parameters as Rel.15. The CHO execution condition is evaluated against the candidate cell set prepared during the preparation phase.

---

## 3. Score-Based Greedy Handover (SBGH)

**Module:** `simulator_sbgh.py`  
**Results folder:** `results/SBGH/` and `results/ideal-SBGH/`

### Description

A proposed heuristic algorithm that continuously evaluates a **score** for each candidate cell and connects the UE to the highest-scoring cell. The score incorporates both signal quality (RSRP) and cell capabilities (bandwidth, carrier frequency), going beyond raw signal strength used by the 3GPP A3 event.

### Scoring function

Defined in `scoring.py`:

$$\text{score} = \alpha \cdot \frac{\text{BW}_\text{user}}{\text{BW}_\text{max}} \cdot p(\text{RSRP})$$

where:

- $\text{BW}_\text{user}$ — user-allocated bandwidth for the candidate gNB's band (Hz)
- $\text{BW}_\text{max} = 400\,\text{MHz}$ — normalisation constant
- $p(\text{RSRP})$ — normalised signal quality:

$$p = \frac{\text{RSRP} - \text{RSRP}_{\min}}{\text{RSRP}_{\max} - \text{RSRP}_{\min}}, \quad \text{clamped to } [0, 1]$$

with $\text{RSRP}_{\min} = -100$ and $\text{RSRP}_{\max} = -80$.

- $\alpha$ — tunable weight (CLI: `--alpha`, default `5000.0`)

### Decision threshold

A handover is only executed if:

$$\frac{\text{score}_{\text{best}}}{\text{score}_{\text{current}}} > 1.25$$

This avoids unnecessary handovers to marginally better cells.

### Variants

| Variant | Delay | Folder |
|---------|-------|--------|
| `ideal-SBGH` | 0 intervals (instantaneous) | `results/ideal-SBGH/` |
| `SBGH` | `DELAY_INTERVALS = 1` interval | `results/SBGH/` |

The ideal variant serves as an upper-bound benchmark.

---

## 4. Multi-Agent Double Deep Q-Network (MA-DDQN)

**Module:** `simulator_gti_dqn.py`  
**Agent:** `dqn.py` — `DQNAgent` class  
**Environment:** `environment.py` — `Environment` class  
**Results folder:** `results/DDQN/`

### Description

A reinforcement learning approach where each UE is controlled by an independent `DQNAgent`. The agent learns a policy mapping radio observations to gNB selection decisions, optimising long-term cumulative throughput while minimising handover cost.

It uses a **Double DQN** architecture (separate policy and target networks) to reduce overestimation of Q-values.

### State space

At each decision step the agent observes 2g + 1 values (g gNBs, Sec. V-A of the paper):

- RSRP of each gNB, quantized as in Table 9: > −60 dBm → 0, (−80, −60] → 0.25, (−100, −80] → 0.5, (−120, −100] → 0.75, ≤ −120 dBm or no measurement → 1
- the serving gNB index (−1 if none)
- occupation of each gNB, quantized as in Table 10: 0 → 0, (0, 0.5] → 0.25, (0.5, 0.75] → 0.5, (0.75, 1) → 0.75, ≥ 1 → 1

### Action space

Discrete: select one of the $N_\text{gNB}$ available gNodeBs.

### Reward

Throughput of the serving gNB / 3.85e8, or −1 if the action was not admitted (occupation) or the UE has no gNB. With `--hoCost interruption`, the throughput of a handover interval is the interrupted throughput; the released latency penalty does not change the reward.

Optional: `min_stay` (`main.py --ddqnMinStay N`, `train_ddqn.py --min-stay N`) holds a UE on its serving gNB for at least N intervals before the next handover; the stored action is the executed one. Default 0 (a handover is possible at every interval).

### Neural network

```
Input  → Dense(32, ReLU) → Dense(32, ReLU) → Dense(nGnbs, linear)
Loss: Huber loss (δ = 1.0)
Optimizer: Adam
```

### Training hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Discount factor γ | 0.9 |
| Replay memory size | 500 |
| Batch size | 100 (replay every 100 intervals) |
| Initial ε (exploration) | 0.9 |
| Min ε | 0.01 |
| ε decay | 0.995 per episode (Table 6) |
| Target network sync rate | every 10 episodes (Table 6); the target starts as a copy of the policy network |
| Learning rate | 0.01 (Adam) |
| Episode | one pass over the training trace; in the online evaluation, 100 intervals |

### Training loop

1. At each time step the agent observes the environment state.
2. With probability ε it chooses a random gNB (exploration); otherwise it picks $\arg\max_a Q(s, a; \theta)$ (exploitation).
3. The experience $(s, a, r, s', \text{done})$ is stored in the replay buffer.
4. After accumulating sufficient experience, a minibatch is sampled and the policy network is updated using the DDQN target:

$$y = r + \gamma \cdot Q(s', \arg\max_{a'} Q(s', a'; \theta); \theta^-)$$

1. Every `sync_rate` episodes the target network weights $\theta^-$ are copied from the policy network.

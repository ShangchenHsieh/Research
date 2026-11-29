# 2026-11-28: fixes for the 5g-handover-sim issue list

Branch `fix/sim-issues-2026-11-28`. Issue list: `5g-handover-sim-issues-2026-11-28.md` (repo root).
Issue 2 (DQN target vs Double DQN) is skipped by decision: we keep the paper's architecture as released.

Sources for the paper values: Rúa-Estévez et al., IEEE OJCOMS 7 (2026), DOI 10.1109/OJCOMS.2025.3649168,
Tables 6, 8, 9, 10 (pp. 12–14). The tables are vector graphics; they were read from pages rendered with
PyMuPDF (`uvx --with pymupdf`), since poppler is not installed.

## What changed

Defaults: the bug fixes (issues 1, 8) change the default DDQN. The methodology changes (issues 3–7)
are options; their defaults reproduce the paper protocol and the released handover cost.

| Issue | Change | Default behaviour |
|---|---|---|
| 1 | `quantize_rsrp` (Table 9) and `quantize_occupation` (Table 10) in `environment.py`. Inputs are now 0, 0.25, 0.5, 0.75, 1 as in the tables. A missing RSRP (−inf) maps to 1 (weakest). | **Changed** (bug fix) |
| 8 | ε × 0.995 once per episode and target sync every 10 episodes (`DQNAgent.end_episode`, Table 6), not per `replay()`. Target network starts as a copy of the policy network. In the online evaluation (one long pass) an episode is 100 intervals (Table 6). | **Changed** (paper value) |
| 8 | Adam learning rate 0.01 (Table 6); the released code used the Keras default 1e-3. | **Changed** (paper value) |
| 8 | `train_agents`: every UE stores the last transition with `done=True`; no extra step on the reset environment. The released loop broke out of the UE loop (only UE 0 stored the last transition, with `done=False`) and then ran one step after `reset()`. | **Changed** (bug fix) |
| 8 | Removed unused `get_target_q_value`, `load`, and `save` (the last referenced a missing `self.model`). Wrong RSRP comment removed. `episode_counter` is saved/loaded with the agent state. | — |
| 4, 5 | `utils.apply_penalty` key `"Interruption"`: in a row with gap share c = min(T, Δ)/Δ, `Throughput`, `RxBytesDiff`, `RxPacketsDiff` × (1 − c); row mean latency + c·cΔ/2 (buffered packets). `utils.handover_penalty(cost, T, HOInterval)`. CLI: `main.py --hoCost interruption --hoInterruption T`, `train_ddqn.py --ho-cost interruption --ho-interruption T`. Applies to all five algorithms. | Off (`latency`: +20 ms, released) |
| 4 | DDQN traces used a hard-coded +0.020 s, whatever `penalty_dict` held. Now `get_traces` applies the configured penalty through `apply_penalty`. | Same value (0.020) |
| 6 | DDQN reward: on a handover step the reward uses the penalized row, so an interruption cost lowers the reward. The latency cost does not change the reward. | No change |
| 7 | `Environment(min_stay=N)` / `allowed_action`: at least N intervals on a gNB before the next handover; the stored action is the executed one. CLI `--ddqnMinStay`, `--min-stay`. | Off (0) |
| 7 (plan item 1) | `handover_metrics.py`: `results/handover-metrics.csv` with handover rate, ping-pong count/share (A→B→A, < 1 s on B), dwell median and 10th percentile, per UE and per algorithm. Written by `main.py` and `train_ddqn.py`. | New output |
| 3 | `simulate_gti_dqn_handover(train_dataframes=...)`, `train_ddqn.py --train-trace <folder>`: train on another mobility realization. **No held-out realization exists yet**; it needs new ns-3 runs. | Off (train on the test trace) |

Docs: `5g-handover-sim/docs/algorithms.md` (state space, reward, hyper-parameter table, penalty models).
The Double DQN text there is unchanged (issue 2 skipped).

## Tests

- `tests/` (TF stubs): 99 → 149 passed. New: Table 9/10 bin edges, interruption arithmetic,
  `handover_penalty`, configured DDQN trace penalty, interrupted reward, `min_stay`, executed action
  stored, terminal transition, `end_episode` calls, held-out trace routing, save/load of `episode_counter`,
  handover metrics, trace column order.
- `tests_tf/` (real TF, `experiments/2026-11-01/.venv-tf`): 6 → 11 passed. New: learning rate 0.01, target
  starts as policy copy, `replay()` neither decays ε nor syncs, `end_episode` decay and sync every 10.
- Tests changed on purpose: the old observation test asserted the broken bins; the released-loop
  equality test of `train_agents` now checks equality up to the last step; the fast-path test inlines the
  removed `get_target_q_value` and no longer expects ε decay in `replay()`; the throughput test expects
  `len(intervals) − 1` steps per episode.

## Smoke tests

`scripts/run_smoke.sh [A B C D E]`; outputs in `outputs/` (not committed).

Run on the uncommitted branch state (`outputs/provenance.txt`). Python 3.12; pandas 2.2.2; TF 2.16.1 /
Keras 3.3.3 for the DDQN.

| Run | What | Result |
|---|---|---|
| A | Replay (A3, CHO, SBGH, ideal-SBGH), 2 UEs × 1000 s, defaults | `results/` **byte-identical** to `2026-11-13/outputs/smoke-clean/nUE-02` (`diff -rq`); only new file `handover-metrics.csv`. A3 25 / CHO 23 handovers, A3 UE-1 and CHO UE-1 3 ping-pongs each, as on 2026-11-13. 262 s. |
| B | A + `--hoCost interruption --hoInterruption 0.02` | `scripts/check_interruption.py`: PASS. Decisions identical for all four; throughput changed only on handover rows (A3 25, CHO 23, SBGH 2, ideal-SBGH 2), each × 0.8; handover-row latency −18.000 ms (+20 → +2 ms). Score A3 92789.27 → 92772.79, CHO 92312.14 → 92297.52, SBGH 89928 → 89927. |
| C | DDQN, 3 UEs, 5 episodes, stride 100, seed 0, online test (same as `2026-11-13/outputs/ddqn-smoke-clean`) | Finishes, no traceback, 148 s. `scripts/check_ddqn.py`: same output files, same CSV columns (order; `gnb/` same set) and rows. Values differ on purpose. Agent state: 495 transitions = 5 × 99, 5 terminal; ε = 0.9 · 0.995⁵ = 0.8777; RSRP inputs {0, 0.25, 0.5}, occupation {0, 0.25, 0.5}; after the online test 104 episodes (5 + 99 × 100 intervals). |
| D | C + `--ho-cost interruption --ho-interruption 0.02 --min-stay 2 --frozen-eval --train-trace <staged copy of the same trace>` | Finishes, 115 s; log says "held-out trace", "min stay 2". Every stay ≥ 2 intervals; each handover row has 0.8 × the raw trace throughput (3 rows). The staged trace is the same data: this checks the code path only. |
| E | `--load` C's model, frozen test | Finishes, 114 s; agent state loaded (no "no agent_state" note). |

Handover metrics (all UEs, 3 × 1000 s): reference code 24,280 handovers (486/UE/min, 19 % ping-pong),
this branch 24,563 (491/UE/min, 20 %). After 5 episodes ε is still 0.88 (0.53 at the end of the online
test), so most actions are random: these numbers test the plumbing, not the policy. The frozen greedy
policy of D made 3 handovers, E 7.

Notes:
- `gnb/GNB-*.csv` column order depends on whether the gNB serves a UE in the first interval
  (`simulate_gnb` builds rows from two dicts with different key order). Existing behaviour; with other
  decisions the order changes. Not changed.
- The `RuntimeWarning` at `occupation.py:35` (2026-11-13 Open item 7) appears 3× in C and 7× in D. Not investigated.
- E's log prints "900 episodes" in the schedule line although it loads a model and does not train
  (existing message, printed before the load branch).

## Found, not fixed

- **No-gNB rows in DDQN traces [code].** `get_traces` calls `get_gnb_data(-1, …)` for a UE without a gNB;
  `dataframes[-1]` is gNB 7, so such a row would carry gNB 7's data, and `simulate_user_restricted`
  would read `gnbResults_list[-1]`. Not triggered in the 2026-11-03 runs (0 rows with `GNodeB = -1`) [data].
- Issue 2 (DQN target, not Double DQN) unchanged by decision; `docs/algorithms.md` still states the
  Double DQN target.

## Open

- A held-out mobility realization for the DDQN test (issue 3): new ns-3 runs with other mobility seeds.
- Rerun the DDQN paper schedule (N = 1, 5, 10, 20; several seeds) on this branch. Results before and
  after are not comparable (issues 1, 8).
- `T_int` sweep {0, 20, 50, 100} ms and `min_stay` ablation (issue list, Tier 2).
- The training environment applies the penalty to one row that stands for 10 s of trace (stride 100);
  see issue 3, time-step mismatch. Not changed.

## Follow-up (same day): CHO FR2 TTT, no-cell DDQN rows, ns-3 timing for new realizations

Branch `fix/cho-ttt-and-no-cell-row`.

### Bug fixes

| Bug | Change | Test |
|---|---|---|
| CHO FR2 TTT [code], [paper] | `simulate_3gpp_cho_handover` passed `TTT * 1.0` for FR2; Table 6 and Sec. V-A give 200 ms = 2 × TTT (`simulate_user`'s default and comments already said 2×). Now 2 × TTT. | `test_cho_driver_uses_twice_the_ttt_for_fr2` (failed: 0.1 ≠ 0.2) |
| DDQN row without a gNB [code] | `get_traces` read `dataframes[-1]` (gNB 7) for a UE with action −1 and wrote `GNodeB = -1`. Now GNodeB NaN, zero data, NaN RSRP/distance (as A3 writes it); the first attach from −1 is not a handover. | `test_trace_row_without_a_serving_gnb_has_no_data` (failed) |

Tests: `tests/` 151 passed, `tests_tf/` 11 passed.

Smoke (`run_smoke.sh A C`, previous outputs kept as `outputs/*-6de1945`):
- DDQN C: all non-PNG/H5 outputs byte-identical to 6de1945 (no −1 rows in this run).
- Replay A: A3, SBGH, ideal-SBGH byte-identical; only CHO changed. CHO handovers to FR2 microcells (gNB 0–5)
  now execute 0.1 s later (e.g. UE-0 15.1 → 15.2 s, 177.2 → 177.3 s); handovers to the FR1 macrocell
  (gNB 6) unchanged (431.5 s, 432.4 s). Counts unchanged (7 and 16). CHO score 92312.14 → 92280.04.

### ns-3 cost of a new mobility realization

`scripts/time_ns3_run.sh <out> <simTime> <seed> <gnb>` runs one UE × gNB in the `5g-handover-sim:arm` image
(built 2026-10-20; its `sim.cc` has the same MD5 as the repo) with the Zenodo `parameters.json` values.
Outputs in `outputs/ns3-timing/` (not committed). Apple Silicon, Docker VM 10 CPUs / 8 GB.

- **Reproduction [data]:** seed 1234, gNB 0, 20 s: all 200 rows identical to `dataset/0/0/traces.csv`
  (position, distance, RSRP, Rx/Tx bytes, latency).
- **Mobility seed [code]:** `sim.cc:1021–1022` seeds both `RngSeedManager` and C `srand`; `rand()` picks the
  spawn corner, path and speed. `main.py:122`: UE u uses seed `base + u`. The Zenodo UEs use 1234–1253, so a new
  base must be ≥ 20 away (base 1235 would give UE 0 the trajectory of Zenodo UE 1).

| Run (seed 3000, 1000 s, 2 runs in parallel) | Wall time | Peak RSS | Rows |
|---|---|---|---|
| UE 0, gNB 0 | 27.1 min | 1.53 GB | 10,000 |
| UE 0, gNB 4 | 35.3 min | 1.57 GB | 10,000 |

Short single runs: 20 s → 31 s, 50 s → 66 s (wall time per simulated second rises with gNB and run length).
Seed 3000 shares one trajectory across gNB runs and differs from Zenodo UE 0; RSRP and throughput ranges are similar.

Estimate for one realization (20 UEs × 8 gNBs = 160 runs): ≈ 83 CPU-hours; R1 + R2 ≈ 165 CPU-hours.
Laptop with 4 parallel runs (8 GB VM): ≈ 20 h per realization. Cluster: needs an amd64 build of `dockerfile`
(the local image is arm64) converted to Apptainer, and the seed-1234 reproduction check repeated on it.

### Generation driver

`scripts/generate_realization.py --dataset <zenodo>/dataset --out datasets/hetnet-R1-seed3000 --base-seed 3000 --jobs 4`
runs only the ns-3 part (not `main.py`, which would also replay all algorithms and train the DDQN on the
released schedule). Zenodo layout (`<ue>/<gnb>/traces.csv`, `parameters.json` with the new `seed`),
`generation_log.csv`, restartable (runs go to `<gnb>.partial/` until complete), refuses an `--out` inside the
dataset and a base seed that overlaps the Zenodo seeds.
Test (2 UEs × 8 gNBs, 2 s): 16 runs OK; rerun skips all 16; base 1240 refused; UE 0 / gNB 0 equals the
1000 s timing run on all rows except `LostPackets` in the final row (packets in flight at teardown count as lost).

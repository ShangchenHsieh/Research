# End-to-end workflow reproduction of Rúa-Estévez et al. (OJCOMS 2026), without DDQN (2026-11-01)

Goal: run the paper's evaluation workflow from the released traces to Fig. 7–9-style plots.
The numbers do not need to match. DDQN is out of scope (see "DDQN weights" below).
Tags: [paper] stated in the paper, [code] checked in the repo, [data] checked on outputs, [ours] our choice or inference.

## Workflow

```
Zenodo traces (read-only)          run_replay.py                           summarize.py
dataset/<ue>/<gnb>/traces.csv ──►  outputs/sweep/nUE-XX/                ──► outputs/summary/
                                   ├─ 0..N-1 -> symlinks to dataset          ├─ summary.csv
                                   ├─ parameters.json (written by us)        └─ metrics_vs_nues.png
                                   └─ results/<ALGO>/  (written by main.py)
```

1. `scripts/run_replay.py` stages one run folder for N UEs and runs the **unmodified** `main.py --trace <folder>`.
   - The dataset has no `parameters.json`, and `main.py --trace` needs one. The wrapper writes it from the dataset
     README provenance table plus `main.py` defaults. `nUEs` comes from this file, not from the CLI [code].
   - `tensorflow` and `simulator_gti_dqn` are replaced by stub modules, so DDQN is skipped.
   - `multiprocessing` start method is set to `fork`. With the macOS default (`spawn`) the A3/CHO worker pool
     re-imports `main.py` without the stubs, fails on `import keras`, and the pool hangs forever.
   - `main.py` writes only to `<folder>/results/`, so the dataset is not modified [code].
2. `scripts/sweep.sh` (+ `scripts/run_one.sh`) runs N = 1…20, as in the paper [paper §V], 6 runs in parallel.
3. `scripts/summarize.py` computes the metrics below for each (N, algorithm) and plots them against N.

Algorithms run (all with code defaults, which match Table 6 except where noted):
`3GPP_A3` (Rel-15 A3), `3GPP_REL16_CHO` (Rel-16 CHO), `SBGH`, `ideal-SBGH` (SBGH with zero decision delay).

## Reproduce

```bash
cd experiments/2026-11-01
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pandas==2.2.2 numpy==1.26.4 matplotlib==3.8.4 pyyaml scipy pytest
R=/Users/sean/Research
scripts/sweep.sh $R/5g-handover-sim $R/dataset-5g-hetnet-handover-evaluation/dataset outputs/sweep 6 20
.venv/bin/python scripts/summarize.py --sweep outputs/sweep --out outputs/summary
```

Software: Python 3.12.15, pandas 2.2.2, numpy 1.26.4, matplotlib 3.8.4 (the repo's pins).
Simulator: `5g-handover-sim` commit `ed7d43c`, not modified. Repo unit tests without TF: 49 passed.
Sweep runs are resumable: a run with `wall_time_s.txt` is skipped.

## Metrics [ours: the paper names the metrics but gives no formulas]

From `results/<ALGO>/ue-restricted/UE-*.csv` (after the M/D/1 load model) and `ue-ideal/` (before it):

| Column | Definition | Paper figure |
|---|---|---|
| `agg_thr_mbps` | mean over 0.1 s intervals of Σ_UE Throughput | Fig. 7 |
| `loss_sat_pct` | Σ(restricted − ideal LostPackets) / Σ ideal RxPacketsDiff: loss from gNB saturation only | Fig. 8 |
| `loss_total_pct` | Σ LostPackets / Σ(RxPacketsDiff + LostPackets): ns-3 channel loss + saturation loss | – |
| `latency_ms` | packet-weighted mean Latency (includes the +20 ms handover penalty and M/D/1 waiting) | Fig. 9 |
| `ho_per_ue` | serving-cell changes per UE over 1000 s (first attach not counted) | not reported |
| `pingpong_pct` | % of HOs that return to the previous cell within 1 s | not reported |
| `worst_ue_mbps` | min over UEs of the UE's mean throughput | not reported |
| `scen_thr_mbps` | cross-check of `agg_thr_mbps` from `scenario.csv` (gNB side) | – |

## DDQN weights: not published (checked 2026-11-01)

- Repo `5g-handover-sim` (all branches, full history): no `.h5`/`.keras`/checkpoint file was ever committed [code].
  The code saves weights to `<trace>/results/.../train_results/agent_model_<ue>.weights.h5` but never ships them.
- GitHub releases v1.2.0 and v1.3.0: no assets.
- Zenodo software 1.0.0 (15772614), 1.1.0 (15863707), 1.2.0 (18313308): 27–31 source files each, no weights.
- Zenodo dataset 22251564: traces only.
- gti-uvigo GitHub org and the first author's account (jmrua): no other related repo.
Conclusion: DDQN can only be evaluated by retraining. The 10-19 benchmark estimates ~46 days for the
released training loop on this Mac; a batched rewrite would be needed first.

## Discrepancies found: paper vs released code vs dataset

| # | Item | Paper | Released code (ed7d43c) | Effect on this run |
|---|---|---|---|---|
| 1 | **A3 and CHO allow only one handover per UE** | – | `handover_started = True` is set on HO (`simulator_3gpp.py:161`, `simulator_3gpp_rel16.py:293`) and never reset; it gates every new A3/CHO event (`:141`, `:175`). Same bug in Zenodo v1.0.0 (`simulator_3gpp.py:142/162`), the version the paper cites [44] | A3/CHO: exactly 1 HO per UE in 1000 s, although a neighbour is > off+hys = 8 dB above the serving cell in 70 % (UE 0) / 80 % (UE 2) of samples [data]. **The baseline is crippled; SBGH's gain over A3/CHO is likely overstated** [ours]. The repo test only asserts that *some* HO happens (`tests/test_simulator_3gpp.py:86`) |
| 2 | A3 `Handovers` field | – | `handovers = True` (boolean), not a counter (`simulator_3gpp.py:163`) | We count HOs from `GNodeB` changes instead |
| 3 | CHO FR2 TTT | 200 ms (Table 6) | 100 ms: outer function passes `TTT_FR2 = TTT * 1.0` (`simulator_3gpp_rel16.py:337-338`), overriding the inner `TTT * 2.0` default (`:57`). FR2 hys 6 dB matches | We ran the code value (100 ms) |
| 4 | SBGH "Handover interval" | 10 s (100 intervals) (Table 6) | **Corrected 2026-11-03: matches.** SBGH re-decides only when `index % HANDOVER_INTERVAL == 0`, with `HANDOVER_INTERVAL = 100` (10 s) (`simulator_sbgh.py:26, 137`). `HOInterval` (0.1 s) is a separate parameter, the penalty duration after a HO. The 11-01 version of this row wrongly said SBGH decides every interval | No discrepancy; explains SBGH's low HO count (≤ 1 decision per 10 s) |
| 5 | Packet-loss definition | "packets that cannot be transmitted due to the saturation" (§V) | load model adds saturation loss to ns-3 channel loss | Paper's A3/CHO "≈40 %" matches our *total* loss (36–43 % at 20 UEs); paper's SBGH "<0.031 %" matches our *saturation-only* loss (0.005 %). One definition cannot give both [ours] |
| 6 | gNB geometry and power | Table 5 / `sc.txt` | `sim.cc` shares one position allocator across bands, so positions and Tx power are shuffled (see memory note / 10-19 review) | gNB 4/5 (28 GHz) get 53 dBm at (0, ±150); gNB 5 dominates A3 association (26.7 % of UE-time at 20 UEs) [data] |
| 7 | `parameters.json` | – | dataset ships without it; `main.py --trace` requires it | written by `run_replay.py` |

## Results (2026-11-01): the workflow runs end to end

Status: **all 20 runs × 4 algorithms completed**, no tracebacks. The dataset is unchanged (`find -newer` over the
dataset since the run start: 0 files). Run time on this Mac: 1 UE = 203 s, 20 UEs = 1260 s per run (all four
algorithms); the whole sweep took ~50 min wall with 6 parallel runs. Bottleneck: the row-by-row `iloc` loops in
`simulate_gnb` (~41 s per algorithm per UE) [data: logs].

Files: `outputs/summary/summary.csv` (table view, all N), `outputs/summary/metrics_vs_nues.png`,
raw per-run results in `outputs/sweep/nUE-XX/results/<ALGO>/`, logs in `outputs/sweep/logs/`.

Aggregate-throughput change vs A3 [data]:

| N UEs | CHO | SBGH | ideal-SBGH | Paper (SBGH vs A3) |
|---|---|---|---|---|
| 3 | −0.0 % | −3.7 % | −3.7 % | – |
| 9 | −9.3 % | +3.4 % | +3.7 % | CHO "close to the proposed solutions" at 7–9 |
| 13 | −7.4 % | +22.2 % | +22.1 % | – |
| 20 | −10.3 % | **+27.9 %** | +27.5 % | **+65.2 %** |

At 20 UEs [data]: latency A3 313 ms, CHO 348 ms, SBGH 19.4 ms (paper: A3 > 500 ms, SBGH < 21 ms).
Saturation loss A3 7.0 %, CHO 7.8 %, SBGH 0.005 %. Total loss A3 36.2 %, CHO 42.8 %, SBGH 18.4 %.

What matches the paper (qualitatively): SBGH ≥ A3 > CHO at high load; SBGH latency stays flat at ~19 ms while
A3/CHO latency explodes once gNBs saturate (N ≥ 12); SBGH saturation loss stays near zero; ideal-SBGH ≈ SBGH.
What does not: the gain is about half the paper's (+28 % vs +65 %); CHO is never better than A3 here
(paper: CHO near SBGH at 7–9 UEs); SBGH is slightly worse than A3 at N = 3.

Caveats [ours]: one mobility realization, one seed, no CIs (same limitation as the paper). The traces are not
the paper's (made with the 2026 ns-3.48 port, see memory note). Handover metrics are degenerate: A3/CHO make
exactly 1 HO per UE (discrepancy #1), SBGH ≤ 1, and ping-pong is 0 everywhere, so HO count and ping-pong carry
no information on this dataset with the released code.

## Open / next steps

1. **Quantify discrepancy #1 (Tier 1, ~1 h).** Run a fixed copy of `simulator_3gpp.py` / `simulator_3gpp_rel16.py`
   (reset `handover_started` once the handover penalty ends) from a folder outside the nested repo, and rerun
   A3/CHO for N = 1…20. Hypothesis: the SBGH gain over a working A3 shrinks below +28 %. This also makes HO count
   and ping-pong informative. Report it upstream as a GitHub issue only after we confirm it.
2. Decide the packet-loss definition to use for comparison (discrepancy #5); keep reporting both meanwhile.
3. Run CHO with the paper's FR2 TTT = 200 ms (discrepancy #3) as a variant.
4. Speed: vectorizing `simulate_gnb` would cut the 20-UE run from ~21 min to seconds. Needed before multi-seed
   sweeps (new ns-3 traces per seed, Docker pipeline from 2026-10-19).
5. DDQN: retrain only after a batched training loop exists (see 10-19 benchmark).

## DDQN training time, released code (2026-11-01, Part B task B1)

Tool: `5g-handover-sim/handover-simulator/tools/bench_ddqn_training.py` (branch `perf/replay-ddqn-runtime`)
(the released training loop from `simulator_gti_dqn.py:52-90` with timers). Env: `.venv-tf` (Python 3.12.15,
TF 2.16.1, Keras 3.3.3: the repo pins). Run: 10 UEs (paper u = 10), 2 episodes × 300 steps, seed 0, on the
released `src/` (identical to `ed7d43c`). Output: `outputs/ddqn-timing/before.json` (+ `.log`).

Measured [data]: the slice took 115 s; `replay()` 105 s (91 %), `act()` 7.2 s, environment 2.8 s (4.7 ms per
step for 10 UEs). Per call: `act()` with the network 10.4 ms (it uses `predict()`), random action 0.001 ms,
`replay(100)` 2.1 s (200 single-sample `predict()` calls + 1 `fit()`).

Extrapolated to one training run, 10 UEs, released ε schedule [ours: extrapolation]:

| Schedule | Total | env | act | replay | Network-call share |
|---|---|---|---|---|---|
| Released code: 900 episodes × 10,000 steps | 33.2 days | 11.8 h | 10.7 days | 21.9 days | 98.5 % |
| Paper (Table 6): 900 episodes × 100 steps | 7.5 h | 7 min | 2.1 h | 5.3 h | 98.4 % |

Not yet measured: the saving from the DQN fast path (Task B2/B3).

Repository note (2026-11-01): Sean removed `5g-handover-sim/.git` on purpose. `~/Research` is now the only
repository (first commit `afe4477`), and the simulator is vendored at upstream `ed7d43c`. The performance work is on
branch `perf/replay-ddqn-runtime` of `~/Research`. The timing harness is at
`5g-handover-sim/handover-simulator/tools/bench_ddqn_training.py` on that branch.

## DDQN fast path: laptop benchmark, before vs after (2026-11-01, Part B tasks B2–B3)

Change (branch `perf/replay-ddqn-runtime`, commit `d25bfac`): `DQNAgent.act()` calls the policy net directly
instead of `predict()`; `replay()` builds its targets with one batched call per network instead of 200
single-sample `predict()` calls. Random draws, the `fit()` call and side effects are unchanged. Tests in
`5g-handover-sim/handover-simulator/tests_tf/` (real TensorFlow) show the outputs are bit-identical to the
released logic (max |diff| = 0.0). Existing suite: 69 passed.

Same harness and arguments as the baseline (10 UEs, 2 episodes × 300 steps), seeds 0 and 1 [data;
`outputs/ddqn-timing/{before,after}{,-seed1}.json`]:

| | Before (released) | After | Saving |
|---|---|---|---|
| 600-step slice | 115–120 s | 5.6–6.3 s | 95 % |
| `act()` with network | 10.4 ms | 0.42 ms | 96 % |
| `replay(100)` | 2.1–2.2 s | 49–53 ms | 98 % |
| One run, paper schedule 900 × 100 [extrapolated] | 7.5–7.7 h | 19–21 min | 95.5 % |
| One run, released schedule 900 × 10,000 [extrapolated] | 33–34 days | 34–37 h | 95.6 % |

After the fix, network calls are ~63 % of the time and the environment ~36 % (4.7–5.3 ms per step for 10 UEs:
`get_observation` and `get_reward` read one pandas row per gNB per call). That is the next hot spot if needed.
Caveats: one laptop (Apple Silicon, TF 2.16.1 CPU); a 600-step slice extrapolated with the released ε schedule.

Also on 2026-11-01: `dataset/parameters.json` (needed by `main.py --trace`, not shipped with the Zenodo data)
was rebuilt by `scripts/make_parameters_json.py`. Six values are derived and checked across all 160 traces;
the rest are `main.py` defaults for `main.py --simTime 1000 --nUEs 20`. Sources: `dataset-parameters.provenance.md` (this folder).
`run_replay.py` now reads it; the N = 1 replay is byte-identical to the sweep.

## DDQN on the paper's training schedule (2026-11-01, branch `feat/ddqn-paper-schedule`)

Problem [paper §V-A + code]: the paper trains on a 100-fold thinned trace (the first interval of each group of
100, so 100 entries 10 s apart, replayed in each of 900 episodes), then evaluates on the full trace with online
learning. The released code trains every episode on all 10,000 intervals (≈ 35 h per run after the `predict()`
fix), which also makes ε decay and target syncs happen 100× per episode instead of once.

Change:
- `simulator_gti_dqn.py`: the released training and evaluation loops moved unchanged into `train_agents()` and
  `evaluate_agents()`; new `thin_dataframes()`. New keyword-only parameters of `simulate_gti_dqn_handover()`:
  `episodes=900`, `train_stride=1`, `online_eval=True`. The defaults keep the released behaviour for `main.py`.
- `train_ddqn.py` (new, in `src/`): runs only DDQN on existing traces; refuses to write inside the trace folder.
- `scripts/summarize.py`: DDQN is the 5th series (palette slots 1–5 validated); x-ticks fixed for sparse sweeps.
- Tests (`tests/test_ddqn_schedule.py`, no TF): the extracted loops give the same calls, rewards and traces as a
  copy of the released loops; thinning takes rows 0, s, 2s, …; a stride-10 run trains on 20 of 200 intervals and
  evaluates on all 200; `main.py`'s positional call still gives 900 full-trace episodes. Suite: 75 + 3 (TF) passed.

Smoke run (3 UEs, 5 episodes, stride 100, seed 0), twice: 144 s each; schedule line in the log "5 episodes x
100 intervals (stride 100); evaluation on 10000 intervals"; identical results for the same seed; no dataset file
changed. With only 5 episodes the agents still explore (ε ≈ 0.5–0.9 during evaluation), so the DDQN numbers
(≈ 8,000 HOs per UE) are not a result.

Commands:
```bash
cd ~/Research/5g-handover-sim/handover-simulator/src
PY=~/Research/experiments/2026-11-01/.venv-tf/bin/python
# Paper schedule, 10 UEs, online evaluation (Step 2: compare outputs/.../rewards.csv with Fig. 6)
$PY train_ddqn.py --trace ~/Research/dataset-5g-hetnet-handover-evaluation/dataset \
    --out ~/Research/experiments/2026-11-01/outputs/sweep/nUE-10 --n-ues 10 --episodes 900 --train-stride 100 --seed 0
# Then include DDQN in the comparison
~/Research/experiments/2026-11-01/.venv/bin/python ~/Research/experiments/2026-11-01/scripts/summarize.py \
    --sweep ~/Research/experiments/2026-11-01/outputs/sweep --out ~/Research/experiments/2026-11-01/outputs/summary
```

## Pre-merge test of the paper schedule: 10 UEs, 900 episodes (2026-11-01)

Ran the "Paper schedule" command above with the branch's `train_ddqn.py` (output `outputs/sweep/nUE-10/`):
1164 s (19.4 min) in total on the laptop; log: "900 episodes x 100 intervals (stride 100); evaluation on 10000
intervals, online learning on"; 10 agents' weights saved; dataset unchanged.

Reward curve vs Fig. 6 (`scripts/plot_ddqn_rewards.py`, plot `outputs/ddqn-rewards-nUE10-paper-schedule.png`)
[data]: 0.650 (episodes 1–10) → 0.651 (10-ep avg at episode 100) → 0.936 (last 10). Paper: 0.28 → 0.32 → ≈ 0.35.
The shape matches (rise, then plateau); the level is 2–3× higher. Likely cause [ours, not verified]: these are not
the paper's traces (2026 ns-3.48 port; shuffled gNB geometry/power puts two 53 dBm 28 GHz cells at (0, ±150)), so a
UE can get close to its 380 Mbit/s nearly everywhere, and reward = throughput / 385 Mbit/s.

N = 10 comparison (`outputs/summary/summary.csv`) [data]:

| N = 10 | A3 | CHO | SBGH | DDQN |
|---|---|---|---|---|
| Aggregate throughput (Mbit/s) | 2926 | 2660 | 3324 | 3591 |
| Worst-UE mean throughput (Mbit/s) | 56 | 56 | 245 | 292 |
| Saturation loss (%) | 0.05 | 0.06 | 0.00 | 0.00 |
| Latency (ms) | 20.9 | 21.7 | 18.2 | 20.9 |
| Handovers per UE (1000 s) | 1 (bug) | 1 (bug) | 0.9 | 1568 |
| Ping-pong (% of HOs) | 0 | 0 | 0 | 74 |

DDQN wins on throughput by switching cells about every 0.6 s, 74 % of the time back and forth. A handover here
costs only +20 ms latency and no throughput (see the 10-19 review), so switching is nearly free. The paper reports
no handover counts. Caveats: one seed; evaluation keeps learning online and runs on the same trajectories the agents
trained on (their thinned version), so this is not a held-out test.

## Saving and reloading DDQN agents (2026-11-01, branch `feat/ddqn-save-load`)

Gaps fixed [code]: (1) weights were saved only before evaluation, although evaluation keeps learning by default;
(2) a saved model could not be loaded (`train = 1` hard-coded). One commit per fix, so each can be reverted alone:

| Commit | Change | Revert |
|---|---|---|
| `84e8283` | save agents again after online evaluation → `train_results/after_eval/` | `git revert 84e8283` |
| `6fa848c` | `load_dir` / `train_ddqn.py --load DIR`: skip training, evaluate loaded agents | `git revert 6fa848c` |
| `64ffffd` | full agent state: Adam optimizer state, ε, replay counter, replay memory (`agent_state_<k>.npz`) | `git revert 64ffffd` |

Saved files per agent k: `agent_model_<k>.weights.h5` (policy + optimizer), `agent_target_model_<k>.weights.h5`,
`agent_state_<k>.npz`. Models saved by the released code (weights only) still load, with a printed note.

Checks: tests 84 (no TF) + 6 (TF) passed. TF tests: reload restores identical weights, all 14 Adam variables and the
agent state; one `replay()` after reload gives exactly the same weights as the original; frozen evaluation after
reload equals frozen evaluation right after training. Real data: smoke model loads (0 training episodes; frozen run
saves nothing, online run saves `after_eval/`; loaded files unchanged by checksum); train → save → reload chain with
state; 3 of 10 agents load from the 10-UE model saved without state files.
Note: after a reload, random draws come from a fresh seed, so online evaluation after a reload is a valid run but
not bit-identical to continuing in the same process. Frozen evaluation is identical.

Usage (cluster: train there, evaluate later):
```bash
PY=~/Research/experiments/2026-11-01/.venv-tf/bin/python
cd ~/Research/5g-handover-sim/handover-simulator/src
$PY train_ddqn.py --trace <dataset> --out <run> --n-ues 10                       # train + online eval
$PY train_ddqn.py --trace <dataset> --out <eval> --load <run>/results/DDQN/train_results --frozen-eval
```

## Fix: empty DDQN throughput plots (2026-11-02, branch `fix/ddqn-throughput-plots`)

Problem [code]: the released code (and our branches) wrote two empty plots.
- `throughput.png` / `throughput.csv` (per training episode): `episode_traces = []` was never filled, so every value
  was `np.mean([])` = NaN (the CSV held `""` rows; 900 of them in the 10-UE run).
- `throughput_test.png` (per evaluation interval): plotted `traces` before `evaluate_agents()` filled it, and the
  expression expected one list per interval, while `env.get_traces()` returns one DataFrame per UE.

Change (`simulator_gti_dqn.py`):
- `step_throughput(env, nUEs)` (new, read-only): Σ over UEs of the trace `Throughput` of the serving gNB at the
  interval `env.step()` just processed; a UE with no serving gNB adds 0 [ours: convention, matches `get_reward`].
- `train_agents()`: averages `step_throughput()` over each episode's steps. Agent calls and rewards unchanged.
- After evaluation (training and `--load` runs): `throughput_test.csv` (new, bit/s, one row per interval =
  Σ_UE `ue-ideal` Throughput) and `throughput_test.png`. Plots in Mbit/s with axis labels.
- Removed a never-saved per-UE throughput plot that also read the empty list.

Checks: tests 87 (no TF; 3 new in `tests/test_ddqn_throughput.py`) + 6 (TF) passed; no RuntimeWarning left
(`-W error::RuntimeWarning`). Real data, 3 UEs, 5 episodes, stride 100, seed 0 (144 s): both plots have data;
`rewards.csv`, `scenario.csv`, `scenario-score.txt`, `ue-ideal/`, `ue-restricted/`, `gnb/` byte-identical to
`outputs/ddqn-smoke-3ue-5ep`; `throughput_test.csv` equals Σ_UE `ue-ideal` Throughput.
Results and metrics in `summarize.py` were never affected: they read `ue-restricted/`.
Earlier outputs (`ddqn-smoke-3ue-5ep`, `sweep/nUE-10`) still hold the empty plots; rerun to regenerate them.

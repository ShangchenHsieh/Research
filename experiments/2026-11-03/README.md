# DDQN retraining with the paper's settings: laptop wall time (2026-11-03)

Goal: train and evaluate the multi-agent DDQN with the settings of Rúa-Estévez et al. (OJCOMS 2026, Vol. 7)
on the improved code, and measure how long the paper's full DDQN workload takes on this laptop.

This folder replaces the undocumented pilot DDQN run in `2026-11-01/outputs/sweep/nUE-10/results/DDQN/`.

## Paper settings [paper, §V-A, p. 13–14]

| Setting | Paper | Code used here |
|---|---|---|
| gNBs g / agents u | "g = 8 and u = 10" | `--n-ues N`, one agent per UE |
| Training | 900 episodes × 100 intervals per episode | `--episodes 900 --train-stride 100` |
| Training trace | "first interval from each consecutive group of 100 intervals" | `thin_dataframes(…, 100)` |
| Batch size | 100 | `replay(100)` |
| γ | 0.9 | 0.9 |
| ε | 0.9, × 0.995 per episode, min 0.01 | same |
| Network | 2 hidden layers × 32, ReLU, linear output, Adam, Huber δ = 1 | same (not re-checked this session) |
| Evaluation | online learning on the full trace; N = 1…20 UEs (Fig. 7–9) | online evaluation, 10,000 intervals |

Gaps in the paper:
- Tables 6 and 8 are images. Text extraction did not capture their values (learning rate, buffer size,
  sync rate). They were not re-checked against the PDF in this session.
- The paper trains "u = 10" agents but reports DDQN for 1–20 UEs (Fig. 7). It does not say how DDQN runs
  for N ≠ 10 (retrain per N, or clone agents). The released code trains one agent per UE, so we retrain per N.

## Code and environment

- Code: worktree `.claude/worktrees/feat-ddqn-save-load` (branch `feat/ddqn-save-load`, commit `491cd73`),
  with the `predict()` speed fix and the paper schedule. Not yet merged to `main`.
  Commit `7cf5b10` (docs only, 14:53, during the first run) moved the branch. `5g-handover-sim/` is identical
  in `491cd73` and `7cf5b10`. The script in use recorded `code_commit` at the end of each run, so the timing
  files can show `7cf5b10`. The script now records it at the start.
- Python 3.12.15, TensorFlow 2.16.1, Keras 3.3.3 (`2026-11-01/.venv-tf`). CPU only.
- Machine: Apple M4, 10 cores, 16 GB. Runs are sequential, one at a time, under `caffeinate -i`.
- Seed 0 (`keras.utils.set_random_seed`, TF op determinism on).

## Run

```bash
cd ~/Research/experiments/2026-11-03
caffeinate -i ../2026-11-01/.venv-tf/bin/python scripts/time_ddqn_runs.py \
  --src ~/Research/.claude/worktrees/feat-ddqn-save-load/5g-handover-sim/handover-simulator/src \
  --python ../2026-11-01/.venv-tf/bin/python \
  --trace ~/Research/dataset-5g-hetnet-handover-evaluation/dataset \
  --out outputs/ddqn-paper-schedule --n-ues 10 20 5 1 --seed 0
```

Phases come from output-file mtimes: train → last `train_results/agent_*.h5`; eval → last
`train_results/after_eval/agent_*.h5`; post → `scenario-score.txt` (gNB replay, restricted replay, metrics).

## Results (2026-11-03, seed 0, one run at a time)

Measured [data: `outputs/ddqn-paper-schedule/timing-seed0.csv`]:

| N UEs | Train | Eval | Post | Total | Reward ep. 0 → 899 | Score |
|---|---|---|---|---|---|---|
| 1 | 89 s | 19 s | 66 s | 173 s (2.9 min) | 0.69 → 1.00 | 47,950 |
| 5 | 435 s | 94 s | 85 s | 613 s (10.2 min) | 0.68 → 0.96 | 227,131 |
| 10 | 888 s | 190 s | 102 s | 1,180 s (19.7 min) | 0.67 → 0.94 | 448,818 |
| 20 | 1,746 s | 391 s | 129 s | 2,266 s (37.8 min) | 0.51 → 0.87 | 845,271 |

Linear fit, total ≈ 65.8 s + 110.2 s × N (max residual 11.6 s, 1.7 %). Training is 87.3 s per UE.
N = 10 repeats the 2026-11-01 pilot (19.4 min, reward 0.65 → 0.94).

Estimated wall time for the paper's DDQN workload (Fig. 7: one training run per N, N = 1…20) [ours: from the fit]:

| Workload | One run at a time | 4 in parallel | 6 in parallel | 8 in parallel |
|---|---|---|---|---|
| N = 10 only (paper's u = 10) | 0.33 h | – | – | – |
| N = 1…20, 1 seed | 6.8 h | 1.8–2.3 h | 1.2–1.5 h | 0.9–1.2 h |
| N = 1…20, 5 seeds | 34 h | 8.5–11 h | 5.7–7.4 h | 4.3–5.6 h |

Parallel ranges: the lower value assumes no slowdown (longest-first scheduling); the upper value assumes a
30 % slowdown per run. The 30 % is a guess. It is not measured. Each run uses one core (`ps -M`: 1 of 53
threads busy), so parallel runs are the main speed-up.

Not included: the paper's malfunction and delayed-malfunction experiments (§V-B), which need other traces.

## Open

- Measure the parallel slowdown with a short pilot (for example 6 runs at once) before planning the seed sweep.
- The workload trains and tests on the same trace (see Limitations).
- Merge `feat/ddqn-save-load` into `main`, then remove the worktrees.

## Limitations

- Training and evaluation use the same trace and the same mobility realization, as in the paper. This run
  reproduces the paper's setup. It does not fix that weakness.
- One seed. The timings are for one machine with other light load present (load average about 2).

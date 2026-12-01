# 2026-11-30: frozen DDQN, sweep of the minimum stay (1, 2, 5, 10 s; no retraining)

## Question

The 1 s test (`../2026-11-30-hpc-minstay/`) gave these results [data]:

- With a 1 s minimum stay, the seed-0 DDQN kept its gain over SBGH (median for N ≥ 8: 12.0 → 12.0 % with
  the interruption cost). The score changed by −0.4 to +0.6 % for every N.
- Handovers per UE per minute fell from 6.3 to 1.5 (interruption cost). But the median dwell was 1.0–1.2 s:
  the agent leaves the gNB as soon as the rule allows it.
- At 20 UEs, SBGH makes 0.04 handovers per UE per minute. SBGH decides every 10 s
  (`HANDOVER_INTERVAL = 100` intervals, `simulator_sbgh.py:26,137`) [code].

This experiment asks: at which hold does the DDQN lose its gain over SBGH?

The main point is 10 s. At a 10 s hold the DDQN cannot change the cell more often than SBGH decides. If the
gain stays, it comes from a better choice of gNB, not from more frequent decisions.

## Method

- Same as the 1 s test. Load the trained seed-0 agents of `../2026-11-28-hpc-baselines/`
  (`train/results/DDQN/train_results`). Test them on the full trace as a frozen greedy policy, with
  `--min-stay K`. No training.
- `Environment.allowed_action` keeps the serving gNB while the UE has been on it for fewer than K intervals
  (`environment.py:236-245`) [code].
- Compare with the frozen test without a hold (same agents) and with SBGH, both from the source run.

Design (in `config.sh`):

| Setting | Value |
|---|---|
| Holds | K = 10, 20, 50, 100 intervals = 1, 2, 5, 10 s |
| N | 4, 8, 12, 16, 20 |
| Handover cost | interruption (20 ms) |
| Seed | 0 |
| Tasks | 4 × 5 = 20 |

The 1 s point repeats 5 tasks of the 1 s test. It is in the design so that all four holds come from one run.
The comparison checks that the 1 s scores are the same as in the 1 s test (section "Checks" in `sweep.md`).

## Metrics

| Metric | Definition |
|---|---|
| Gain vs SBGH | score / SBGH score − 1. Score = total received data (`scenario-score.txt`). |
| Change vs no hold | score / score of the frozen DDQN without a hold − 1 |
| HO/UE/min | handovers per UE per minute (`handover-metrics.csv`) |
| Median dwell | median time on one gNB between two handovers |
| Shortest stay | minimum dwell over all UEs, from the per-UE traces. Must be ≥ the hold. |
| Return share (10 s) | share of handovers that go back to the previous gNB within 10 s |

Ping-pong (return within 1 s) is not in the tables. Any hold of 1 s or more makes it 0 by definition. The
return share uses the same function (`handover_stats`) with a 10 s window.

## How to read the result

- **Gain stays at 10 s.** The gain comes from the choice of gNB. The fast switching is a side effect of the
  small handover cost.
- **Gain falls at 2–10 s.** This result is biased against the DDQN: the agents were trained without a hold.
  The loss is an upper bound for the cost of the hold, not its true cost. The next step is then to train
  with the hold (needs the time-step fix below).
- The best hold cannot be selected from the score. With a 20 ms handover cost, the score always prefers the
  shortest hold. The hold is a fairness test.

## Limits

- The agents were trained without a hold. This tests the trained policy under a constraint.
- Training with a hold needs a fix first: `min_stay` counts intervals, and one training interval is 10 s
  (stride 100), but one test interval is 0.1 s [code].
- One seed, one handover cost. Same trace for training and test.

## Run (login node of spartan03)

The source run's outputs (with the agents) must be on the cluster. They are not in git.

```bash
cd ~/Research && git pull
cd experiments/2026-11-30-hpc-minstay-sweep
cp ../2026-11-30-hpc-minstay/config.local.sh .   # MAIL_USER; not in git
bash scripts/submit.sh --dry-run                 # check the "Design:" line: 10 20 50 100 x interruption x 4..20 x 0 = 20
bash scripts/submit.sh
```

`config.local.sh` must hold only personal settings (MAIL_USER, PARTITION). A line such as `TRAIN_SEEDS=(1)` or
`N_LIST=(...)` overrides the design; the dry run shows it in the "Design:" line.

If the source outputs are gone, extract the tarball and point to it:
`SOURCE_OUT=<extracted>/outputs bash scripts/submit.sh`.

Expected time: like the 1 s test, at most ~45 min per task. All 20 tasks run in parallel, so about 1 h.

## Output

| What | Where |
|---|---|
| Summary and per-N tables | `outputs/summary/sweep.md`, `sweep.csv` |
| Runs | `outputs/runs/ddqn/interruption/nUE-XX/seed-0/test-frozen-minstay<K>/` |
| Task status, logs | `outputs/status/sweep/`, `outputs/logs/` |

The comparison job sends the Slurm mail. It exits 1 (mail says FAILED) in two cases: a task is missing or
failed, or a stay between two handovers is shorter than its hold.

Results are not pushed automatically. Copy the summary to the Mac:

```bash
scp -r <SJSU_ID>@coe-hpc1.sjsu.edu:Research/experiments/2026-11-30-hpc-minstay-sweep/outputs/summary \
  ~/Research/experiments/2026-11-30-hpc-minstay-sweep/outputs/
```

## Tests done on 2026-11-30 (Mac)

Isolated copy of this folder, with agents from a 2-episode training (N = 2, interruption cost):

- `bash -n` on all scripts. `submit.sh --dry-run` with the real config: 20 tasks, names `hold<K>-interruption-nXX-s0`.
- Two array tasks (K = 10, 20), about 95 s each. The log says "min stay 10 intervals" and
  "min stay 20 intervals". A second run of a task is skipped.
- Comparison: exit 0. Shortest stay 1.0 s (hold 1 s) and 2.0 s (hold 2 s). Handovers per UE per minute
  2.34 → 0.48 → 0.30.
- Failure checks: a removed status file gives MISSING and exit 1. 1 s results put in the 2 s folder give
  "shortest stay 1.00 s < hold" and exit 1.
- 1 s cross-check: an identical score gives "max difference 0.0000 %". A score changed by 0.1 % gives 0.0999 %.
- The scores of the 2-episode agents are below SBGH. This is expected and tests only the pipeline.

# 2026-11-30: frozen DDQN with a minimum stay (no retraining)

## Question

In the seed-0 run (`../2026-11-28-hpc-baselines/`), the DDQN scored 4–14 % above SBGH for N ≥ 8, but it
changed cells about every 0.1 s (median dwell 0.1 s, ping-pong share 0.58–0.89) [data]. A3, CHO and SBGH
have a hold rule (A3 margin 8 dB + TTT; SBGH decides every 10 s) [code]. The DDQN has none (`min_stay = 0`).

Does the DDQN keep its gain when it must stay at least 1 s on a gNB?

- Score about the same → the fast switching was not the source of the gain.
- Score drops → the gain depends on the switching.

## Method

- Load the trained agents of the source run (`train/results/DDQN/train_results`, the weights before the
  online test). No training.
- Test them on the full trace as a frozen greedy policy, with `--min-stay 10` (10 × 0.1 s = 1 s).
  This is the source run's frozen test plus one flag.
- `Environment.allowed_action` keeps the serving gNB while the UE has been on it for fewer than
  `min_stay` intervals (`environment.py:236-245`) [code].
- Compare with the source run's frozen test (same agents, no min stay), SBGH and A3.

Design: N = 1…20, costs `latency` and `interruption`, seed 0 → 40 tasks. Settings are in `config.sh`.

Limits:
- The agents were trained without the hold rule. This tests the trained policy under a constraint. It does
  not test a policy trained with the rule.
- Training with the rule needs a fix first: `min_stay` counts intervals, and one training interval is 10 s
  (stride 100), but one test interval is 0.1 s [code] (same time-step mismatch as issue 3).
- One seed. Same trace for training and test.

## Run (login node of spartan03)

The source run's outputs (with the agents) must be on the cluster. They are not in git.

```bash
cd ~/Research && git pull
cd experiments/2026-11-30-hpc-minstay
cp ../2026-11-28-hpc-baselines/config.local.sh .   # MAIL_USER; not in git
bash scripts/submit.sh --dry-run                    # pre-flight: checks all 40 agent folders
bash scripts/submit.sh
```

If the source outputs are gone, extract the tarball and point to it:
`SOURCE_OUT=<extracted>/outputs bash scripts/submit.sh`.

For seed 1 later: set `TRAIN_SEEDS=(1)` and
`SOURCE_OUT=$REPO_ROOT/experiments/2026-11-30-hpc-seed1/outputs` in `config.local.sh`, and submit again.

Expected time: like the source frozen test, at most ~45 min per task, 16.5 task-hours in total [data].

## Output

| What | Where |
|---|---|
| Comparison (headline + one table per cost) | `outputs/summary/compare.md`, `compare.csv` |
| Runs | `outputs/runs/ddqn/<cost>/nUE-XX/seed-S/test-frozen-minstay10/` |
| Task status, logs | `outputs/status/minstay/`, `outputs/logs/` |

The comparison job sends the Slurm mail. It exits 1 (mail says FAILED) if a task is missing or failed, or if
a stay between two handovers is shorter than 1 s (p10 dwell < 1 s: the rule did not work).
Results are not pushed automatically. Copy the summary to the Mac:

```bash
scp -r <SJSU_ID>@coe-hpc1.sjsu.edu:Research/experiments/2026-11-30-hpc-minstay/outputs/summary \
  ~/Research/experiments/2026-11-30-hpc-minstay/outputs/
```

## Tests done on 2026-11-30 (Mac)

- `bash -n` on all scripts; `submit.sh --dry-run` with the pre-flight.
- End to end for one task (N = 1, latency cost; agents from a 2-episode training): min-stay test 66 s, the log
  says "min stay 10 intervals", a second run of the task is skipped, comparison written, exit 0.
  With a status file removed, the comparison reports MISSING and exits 1.
- `pytest tests -k min_stay`: 4 passed.
- Not shown by the smoke test: the rule changing a decision (the 2-episode agent made one handover).
  The unit tests cover that.

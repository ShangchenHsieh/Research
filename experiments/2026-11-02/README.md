# DDQN smoke check after the throughput-plot fix (2026-11-02)

Goal: confirm that the fix for the empty DDQN throughput plots (commit `491cd73` on branch `feat/ddqn-save-load`)
works, and that it changes nothing else. Method: rerun the 2026-11-01 smoke run with the same settings and compare.
Tags: [code] checked in the repo, [data] checked on outputs.

## Run

Code: branch `feat/ddqn-save-load` at `491cd73` (worktree `.claude/worktrees/feat-ddqn-save-load`). Not merged into `main`.
Settings: 3 UEs, 5 episodes, train stride 100, online evaluation, seed 0 (same as `2026-11-01/outputs/ddqn-smoke-3ue-5ep`).
Env: `2026-11-01/.venv-tf` (Python 3.12.15, TF 2.16.1, Keras 3.3.3).

```bash
cd ~/Research/.claude/worktrees/feat-ddqn-save-load/5g-handover-sim/handover-simulator/src
~/Research/experiments/2026-11-01/.venv-tf/bin/python train_ddqn.py \
    --trace ~/Research/dataset-5g-hetnet-handover-evaluation/dataset \
    --out ~/Research/experiments/2026-11-02/outputs/ddqn-smoke-3ue-5ep \
    --n-ues 3 --episodes 5 --train-stride 100 --seed 0 \
    2> ~/Research/experiments/2026-11-02/outputs/ddqn-smoke-3ue-5ep.stderr.log
```

## Result: the fix is in place [data]

- Exit code 0, no traceback, 142.0 s. Scenario score 111145, the same as on 2026-11-01.
- `throughput.csv` (per training episode): 5 of 5 values are finite (840–851 Mbit/s). On 2026-11-01: 0 of 5 (all empty).
- `throughput_test.csv` (new, per evaluation interval): 10,000 rows, all finite, equal to Σ over UEs of
  `ue-ideal/UE-*.csv` Throughput. Mean 889.2 Mbit/s.
- `throughput.png` and `throughput_test.png` show data (checked by eye).
- All other CSV/TXT outputs (17 files: `rewards.csv`, `scenario.csv`, `scenario-score.txt`, `ue-ideal/`,
  `ue-restricted/`, `gnb/`) are byte-identical to 2026-11-01. Only `throughput.csv` differs, as expected.
- New files compared with 2026-11-01, all expected from the save/load commits on this branch:
  `train_results/agent_state_*.npz` and `train_results/after_eval/`.

## Open

- `2026-11-01/outputs/sweep/nUE-10` (paper schedule, 10 UEs) still holds the empty plots. Rerun (~20 min) for real
  throughput plots.
- Merge `feat/ddqn-save-load` into `main`.

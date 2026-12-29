# 2026-12-28 – Baselines with and without a cell failure (HPC)

**Question.** How do the handover rules behave when two cells fail silently, in the failure setting of the base
paper (Rúa-Estévez et al., OJCOMS 2026)? These runs are the baselines for the later method.

## Design

| Factor | Values |
|---|---|
| Scenario | `normal` (no failure), `fault0` (failure from the start), `fault300` (failure at 300 s) |
| Rules | A3, CHO, SBGH, ideal-SBGH; DDQN online and DDQN frozen, each with a minimum stay of 0, 1, 2, 5, 10 s |
| Phones (N) | 4, 8, 10, 12, 16, 20 (10 = the paper's delayed-failure case) |
| DDQN seeds | 0 and 1 (agents of `2026-11-28-hpc-baselines` and `2026-11-30-hpc-seed1`; no new training) |
| Handover cost | 20 ms interruption |

Jobs: 1 preparation, 36 DDQN tasks (10 rules each), 18 baseline tasks, 1 analysis.
The `normal` scenario runs again, so that all scenarios use the same code, N, seeds and protocol. The analysis
compares its scores with the November runs where a matching file exists.

- *Online*: the agent keeps learning during the test. This is the paper's protocol [paper, Sec. V].
- *Frozen*: the agent takes the action with the largest Q value and does not learn.

## Failure model

| | |
|---|---|
| Failed cells | The two FR2 microcells on the right side, at (200, ±50) m [paper, Fig. 10]. These are trace folders **2 and 3** [data]. |
| Packet loss | 99–100 % [paper] |
| Latency | 10–15 × the channel latency [paper] |
| Not changed | Signal (RSRP), channel, assigned bandwidth, sent packets [paper] |
| Distribution | Uniform, independent per phone, cell and 0.1 s row, seed 0 [ours; the paper gives only the ranges] |
| Agents | Trained without a failure [ours; the paper does not say if its offline training had the fault] |

`scenario/sc.txt` lists the cells in another order than the trace folders. `make_fault_trace.py` therefore checks the
position of each failed cell against the `Distance` column and stops if they differ.
The simulator code does not change: the fault is in a copy of the trace (`outputs/traces/`), and every rule reads it.

## Run (cluster login node, in the clone that has the November outputs)

```bash
cd experiments/2026-12-28-hpc-failure-baselines
echo 'MAIL_USER=you@sjsu.edu' > config.local.sh
bash scripts/submit.sh --dry-run    # checks the trace, the environment and all trained agents; submits nothing
bash scripts/submit.sh
```

If the agents are in another folder, set `SOURCE_S0` and `SOURCE_S1` in `config.local.sh`.
To run again after a failure, use the same command: finished runs are skipped.

Results: `outputs/summary/summary.md`, `runs.csv` and the figures. The mail subject of `hosim-fail-analyze` says FAILED
if a run is missing or a check fails; the last section of `summary.md` lists the reasons.

## Metrics

`scripts/failure_metrics.py` has the definitions. The main ones, for `fault300`:

- data per phone in the 30 s after the failure;
- time until an affected phone leaves the failed cell (affected = on a failed cell in the last row before the failure);
- time until an affected phone is back at 90 % of its throughput of the 10 s before the failure (1 s mean);
- share of phone-time on failed cells, and moves into failed cells;
- time until the DDQN reaches the throughput of A3 and of SBGH (30 s mean).

## Checks in the analysis

1. No stay is shorter than the minimum stay.
2. Before 300 s, each rule makes the same decisions in `fault300` and `normal`.
3. After the failure, a failed cell delivers at most 11 Mbit/s in any 0.1 s row (1 % of the largest burst in the trace,
   979 Mbit/s, plus rounding).

## Row alignment

The A3 and CHO code writes the cell and the data of a 0.1 s row into the next row [code]. SBGH and the DDQN do not.
The analysis moves the A3 and CHO rows back by one (`align_rows`). The simulator, the `score` and the
handover metrics do not change. Without this step, A3 and CHO show one healthy row after the failure.

## Limits

- One trace: the DDQN was trained on a sample of the trace that is also the test trace, as in November.
- One failure time, one failure pattern and two DDQN seeds. The runs give no confidence interval.
- The online test starts with an empty replay memory, because the saved agents do not contain it. In the November
  online test the memory still held the training samples. The online scores can therefore differ from November.
- The published curves of the paper are not a baseline for an improvement claim. Compare with the online DDQN of this run.

## Local checks (Mac, 2026-12-28)

8 unit tests passed. All job scripts ran with a 60 s cut of the trace, 3 phones and agents with 5 training episodes:
all runs finished and all checks passed. The numbers of that run have no meaning. No Slurm job was run.

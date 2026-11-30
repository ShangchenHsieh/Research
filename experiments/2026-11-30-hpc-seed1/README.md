# 2026-11-30: DDQN seed 1 on the SJSU CoE HPC

Purpose: a second DDQN training seed (seed 1) for the run in `../2026-11-28-hpc-baselines/` (seed 0).
With two seeds we can see if the DDQN result of seed 0 is stable. Two seeds do not give a useful
confidence interval; that needs ≥ 5 seeds.

Background (2026-11-28 run, seed 0, `results/hpc-baselines-20261129-0143`) [data]:
- The DDQN scored 4–14 % above SBGH for N ≥ 8, with 5–45 handovers/UE/min (median per setting),
  ping-pong share 0.58–0.89 and median dwell time 0.1 s.
- The gain did not grow with the handover rate (r = −0.20 over 64 DDQN runs, N ≥ 5).
- A3, CHO and SBGH are deterministic on the trace. The two handover costs change their score by ≤ 0.02 %.

Changes from the 2026-11-28 copy (`config.sh` only; the scripts are identical):

| Setting | 2026-11-28 | This run |
|---|---|---|
| `TRAIN_SEEDS` | `(0)` | `(1)` |
| `PARTITION` default | `compute` | `nodes` (spartan03 has no `compute` partition) |
| `RESULTS_BRANCH_PREFIX` | `results/hpc-baselines` | `results/hpc-seed1` |
| `GIT_MAX_TOTAL_MB` | 700 (committed) | 800 (seed 0 selection was 648.7 MB) |

Everything else is the same: N = 1…20, costs `latency` and `interruption`, 900 episodes, stride 100.
The baseline array runs again. It is the same computation as on 2026-11-28, so its scores must be equal
to those of seed 0 (a determinism check). It runs in parallel with the DDQN and does not add wall time.
The tarball name is still `hpc-baselines-full-<date>.tar.gz` (hard-coded in `finalize.sbatch`).

The summary of this run has seed 1 only. Combining seeds 0 and 1 is a later step.

## Run on the cluster (short form)

```bash
cd ~/Research && git pull
cd experiments/2026-11-30-hpc-seed1
cp ../2026-11-28-hpc-baselines/config.local.sh .   # MAIL_USER (and PARTITION); not in git
bash scripts/submit_all.sh --dry-run
bash scripts/submit_all.sh
```

Setup (`00_setup_login.sh`) is not necessary again: the software in `~/hosim-sw` is shared.

The rest of this file is the 2026-11-28 README, with the folder paths changed.

---

# 2026-11-28: corrected baselines and DDQN on the SJSU CoE HPC

Purpose: run every algorithm with the bug fixes on the Zenodo trace, for N = 1…20 UEs, as in the paper's
Figs. 7–9. The result is the corrected baseline set. It uses one trace and one DDQN seed. It has no
new mobility realizations.

The run is unattended. You run two commands on the login node. When the last job ends, the results go to
a new git branch and Slurm sends an e-mail.

## What runs

```
tests ──┬──> train array (DDQN, one task per N) ──> DDQN frozen-test array ──┐
        └──> baseline array (A3, CHO, SBGH, ideal-SBGH, one task per N) ──────┴──> finalize (push, e-mail)
```

| Stage | Script | What it does |
|---|---|---|
| 0 | `scripts/00_setup_login.sh` | Login node, once. Installs the software (see below). Checks the trace and the code commit. |
| 1 | `slurm/tests.sbatch` | The simulator's unit tests (`tests/`, `tests_tf/`) on a compute node. The other stages need a pass. |
| 2 | `slurm/train_array.sbatch` | DDQN for each N, paper protocol [paper, §V-A]: 900 episodes on the 100-fold thinned trace, then an online test on the full trace (the agents keep learning). |
| 3 | `slurm/ddqn_test_array.sbatch` | The trained agents of stage 2 (weights before the online test), tested as a frozen greedy policy (ε = 0, no updates). |
| 4 | `slurm/baseline_array.sbatch` | A3 (Rel-15), CHO (Rel-16), SBGH, ideal-SBGH for each N, with the unmodified `main.py --trace`. Runs in parallel with stages 2–3. |
| 5 | `slurm/finalize.sbatch` | Checks every task. Writes the summary, the tarball and the results branch. Sends the e-mail. |

Settings are in `config.sh`. Defaults: N = 1…20, seed 0, and two handover costs. Each cost is one
full run of all five algorithms (A3, CHO, SBGH, ideal-SBGH, DDQN):

| `COSTS` value | Effect on the handover row (0.1 s) | Notes |
|---|---|---|
| `latency` | mean latency + 20 ms; throughput unchanged | released code; comparable with the paper |
| `interruption` | no data for T = 20 ms: throughput × 0.8, latency + 2 ms (buffered packets) | the DDQN reward uses the reduced throughput |

Source: `utils.handover_penalty` / `apply_penalty`; `main.py:289` passes one cost to all five algorithms.
Caveat [ours]: in DDQN training one row stands for 10 s (stride 100), but the penalty is applied as for a
0.1 s row (issue 3, time-step mismatch), so the interruption cost is stronger in training than in the test.

Tasks: 40 train, 40 DDQN frozen-test, 40 baseline. To add seeds, set `TRAIN_SEEDS=(0 1 2)` and submit
again. Finished tasks are not repeated.

## Software that setup installs

The cluster does not need to have Python or any package. Setup installs everything into `~/hosim-sw/`
without root:

| Software | Source |
|---|---|
| micromamba | static binary from micro.mamba.pm |
| Python 3.12, git | conda-forge |
| TF 2.16.1, Keras 3.3.3, pandas 2.2.2, NumPy 1.26.4, matplotlib 3.8.4, h5py 3.11.0, PyYAML 6.0.3, pytest 9.2.0 | PyPI (`requirements-hpc.txt`, the versions of the Mac smoke tests) |

The cluster must have: bash ≥ 4, curl, tar, bzip2, Slurm, and internet on the login node. Setup checks these.
No Docker, container or ns-3 is necessary: this run uses the existing trace only.

## Before you start (on the Mac)

1. Get HPC access. Students cannot request it. Your advisor requests it with the form on
   https://www.sjsu.edu/cmpe/current-students/hpc.php.
2. The cluster clones `main`. `config.sh` lists the fix commits that the run must contain
   (`REQUIRED_COMMITS`): `ae78a40` and `d7d5603` (CHO FR2 TTT, DDQN rows without a gNB). Both are on
   `main` since 2026-11-28. Setup and the report say if one is missing.
3. Push `main` to GitHub.
4. Copy the trace to the cluster. It is not in git. Connect to the campus network or VPN first:

   ```bash
   rsync -av ~/Research/dataset-5g-hetnet-handover-evaluation/dataset/ \
     <SJSU_ID>@coe-hpc1.sjsu.edu:Research/dataset-5g-hetnet-handover-evaluation/dataset/
   ```

   If `parameters.json` is not copied, setup rebuilds it with
   `experiments/2026-11-01/scripts/make_parameters_json.py`.

## GitHub access from the cluster

The results branch is pushed from the cluster. On the login node:

1. `ssh-keygen -t ed25519`
2. Add `~/.ssh/id_ed25519.pub` to GitHub: an account SSH key, or a deploy key with write access for this repo only.
3. Clone with the SSH URL (below).

## Run (on the cluster)

```bash
ssh <SJSU_ID>@coe-hpc1.sjsu.edu
git clone git@github.com:ShangchenHsieh/Research.git ~/Research
cd ~/Research
git config user.name "<name>"; git config user.email "<e-mail>"
cd experiments/2026-11-30-hpc-seed1
echo 'MAIL_USER=<you>@sjsu.edu' > config.local.sh      # not committed
bash scripts/00_setup_login.sh                          # once; prints sinfo at the end
bash scripts/submit_all.sh --dry-run                    # shows the sbatch commands
bash scripts/submit_all.sh
squeue -u $USER
```

If `sinfo` shows another partition name or shorter limits, change `PARTITION` and the `T_*` values in
`config.sh` before the submit. The HPC page gives two limits for `compute` (24 h in the text, 12 days in
the table). The longest task here asks for 12 h.

Expected run time [ours, from the Mac M4; cluster CPUs not measured]: DDQN train + online test takes
about 66 s + 110 s × N per task (`2026-11-03`), so the N = 20 task takes about 38 min. The tasks run in
parallel. The baselines for all N took about 50 min with 6 parallel runs (`2026-11-01`).

## When it ends

You get one e-mail from Slurm for the finalize job:

- `COMPLETED`: every task finished, the summary was made, and the results branch was pushed.
- `FAILED`: a task failed or is missing (for example, killed at the time limit), or the push failed.
  The summary of all finished runs is still made.

If the node has a `mail` command, a second e-mail has the full report. The report is also in
`outputs/summary/pipeline-report.txt`.

| What | Where |
|---|---|
| `summary/summary.md` (one table per metric: rows N, columns algorithms), `summary.csv`, `runs.csv`, plots, provenance; per-run CSVs (`scenario.csv`, `handover-metrics.csv`, `rewards.csv`, `throughput*.csv`), `scenario-score.txt`, run manifests, logs | git branch `results/hpc-seed1-<date>` |
| Everything, also network weights and per-interval CSVs (`ue-restricted/`, `ue-ideal/`, `gnb/`) | `~/hosim-results/hpc-baselines-full-<date>.tar.gz` on the cluster |

The selection rules are in `scripts/select_for_git.py`. A file > 25 MB is not pushed. If the selection
is > 600 MB, nothing is pushed.

Copy the tarball to the Mac:

```bash
scp <SJSU_ID>@coe-hpc1.sjsu.edu:hosim-results/hpc-baselines-full-*.tar.gz ~/Research/experiments/2026-11-30-hpc-seed1/
```

If the push failed (for example, no internet on the compute node), run this on the login node:
`bash scripts/publish_results.sh`.

## After a failure

1. Read `outputs/summary/pipeline-report.txt` and the logs in `outputs/logs/`.
2. Fix the cause (for example, increase a `T_*` time limit in `config.sh`).
3. Run `bash scripts/submit_all.sh` again. Tasks with an `ok` status are skipped.

## Tests done on 2026-11-28 (Mac, not on the cluster)

- `bash -n` on all scripts, task tables (20 train, 20 DDQN-test, 20 baseline tasks; names unique) and
  `submit_all.sh --dry-run`, in bash 5 (Docker).
- End to end with the real stage scripts, in a throwaway copy of the repo with a local bare git remote
  (N = 2, 2 episodes, the Mac TF environment in place of `~/hosim-sw/env`):
  tests (23 s), train, frozen test, baselines, a resubmitted train task (skipped: "already done"), and
  finalize: summary, tarball, results branch pushed (41 files; no weights or per-interval CSVs), exit 0.
  A3 and CHO scores equal the 2026-11-28 smoke test (92,789 and 92,312), and A3 has
  0.75 handovers/UE/min = 25 handovers / (2 UEs × 1000 s), as in that test.
- Bug found and fixed in that test: the summary column `ho_per_ue` + `_min` overwrote the metric
  `ho_per_ue_min`. Aggregate columns now use `__min` / `__max`, and an assertion checks for name collisions.

## Not verified (check on the first run)

- Partition name, time limits and Slurm options on the cluster.
- Internet on compute nodes (for the push; fallback above) and a `mail` command (fallback: Slurm mail).
- `TF_NUM_INTRAOP_THREADS` limits TensorFlow threads [ours; not checked in the TF 2.16 source].
  `--cpus-per-task` also limits the job.
- Run times on the cluster CPUs.

## Limits of this run

- The DDQN is trained and tested on the same trace (paper protocol and frozen test). These numbers are
  not held-out performance (issue 3 of `5g-handover-sim-issues-2026-11-28.md`).
- One DDQN seed: no confidence interval for the DDQN. The baselines are deterministic.
- The numbers depend on the code commit. `summary/provenance.txt` records the commit and whether each
  fix commit is present.

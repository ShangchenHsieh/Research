# 2026-11-13: A3/CHO handover fixes (latch, penalty)

Branches:
- Bug 1 (latch): `fix/a3-cho-handover-latch` (from `main` at `afe4477`), commit `1f0c11c`.
- Bug 2 (penalty): `fix/handover-penalty-latency` (stacked on `1f0c11c`), commit `69e670d`.
- Bug 3 (A3 stale row): `fix/a3-stale-serving-row` (stacked on `69e670d`), committed (tip of that branch).

Tags: **[code]** checked in the repo, **[data]** checked on outputs, **[ours]** our inference.

## Problem [code]

- A3 (`simulator_3gpp.py`) and CHO (`simulator_3gpp_rel16.py`) set `handover_started = True` when a
  handover executes (A3 `:161`, CHO `:293`). No line resets it.
- The A3 entry check (A3 `:141`) and the CHO neighbour scan (CHO `:175`) run only when the flag is `False`.
- Result: each UE hands over at most once. In the 2026-11-01 sweep (N = 5, 10, 20), every UE has exactly
  one serving-cell change under A3 and under CHO [data].

## Fix [code]

In both files, at the end of the penalty countdown:

```python
if handover_started and handover_remaining_time <= 0:
    handover_started = False
```

The flag now means "handover in progress". It ends when the existing interruption timer
(`penalty_time` = `HOInterval` = 0.1 s) is over. With `interval` = 0.1 s, the UE can start a new
A3 check one step after the handover.

## Tests

- New: `tests/test_simulator_3gpp.py::test_simulate_user_can_hand_over_again_after_first_handover`.
- New file: `tests/test_simulator_3gpp_rel16.py` (single-handover control + regression).
- Trace: strongest cell gNB 0 → gNB 1 → gNB 0, 30 dB swings, paper parameters (Hys 5 dB, A3Offset 3 dB, TTT 0.1 s).
- Before the fix: both regression tests fail with `[0, 1]`. After: `[0, 1, 0]`. Full suite: 72 passed.

## Smoke test on the Zenodo traces

`scripts/run_smoke.sh 2` runs the unmodified `main.py --trace` pipeline (through
`experiments/2026-11-01/scripts/run_replay.py`) for 2 UEs × 1000 s, then
`scripts/count_handovers.py` compares with `experiments/2026-11-01/outputs/sweep/nUE-02` (unfixed code,
same N, same parameters). Wall time: 242 s.

| Algorithm | HO/UE before (min/mean/max) | HO/UE after (min/mean/max) | Ping-pongs after (≤ 1 s) |
|---|---|---|---|
| A3  | 1 / 1.0 / 1 | 7 / 12.5 / 18 | UE-0: 0, UE-1: 3 |
| CHO | 1 / 1.0 / 1 | 7 / 11.5 / 16 | UE-0: 0, UE-1: 3 |

- The first handover of each UE is the same as before (for example, A3 UE-0 at t = 13.6 s, gNB 4 → 5) [data].
  So the fix changes behaviour only after the first handover.
- SBGH and ideal-SBGH output CSVs are byte-identical to the baseline [data]. The fix touches only A3/CHO.
- Per-UE table: `outputs/smoke/handover_counts_nUE-02.csv`. Provenance: `outputs/smoke/provenance.txt`.

## Bug 2: the 20 ms handover penalty was never applied (A3, CHO, SBGH, ideal-SBGH)

### Problem [code]

- `main.py:223` sets `penalty_dict = {"Latency": 0.020}`. The docs (`docs/algorithms.md` §1) say each handover
  adds 20 ms to the latency of the new serving cell for one `penalty_time` period.
- **Blocker 1, all four algorithms:** `apply_penalty()` (`utils.py`) looked for the column `Latency`. A3, CHO and SBGH
  pass raw trace rows, whose column is `LatencySum`. The helper skipped the key without notice.
- **Blocker 2, A3 only:** the pool call in `simulate_3gpp_handover` (`simulator_3gpp.py:219`) passed only 10
  positional arguments. Every A3 UE ran with `penalty_dict=None`. CHO passes it.
- **The DDQN was not affected:** `environment.py:344` renames `LatencySum` to `Latency` and then adds 20 ms in its own code.
  Before this fix, the DDQN was the only algorithm that paid the penalty.
- The old `apply_penalty()` tests used a row with a `Latency` column, so they did not catch Blocker 1.

### Fix [code]

1. `utils.apply_penalty()`: map the key `Latency` to `LatencySum` when the row has no `Latency` column.
   Raise `KeyError` when a key matches no column, so that a penalty is never skipped without notice again.
2. `simulator_3gpp.py:219`: pass `penalty_dict` to `simulate_user` (`kwds={'penalty_dict': penalty_dict}`).

The model is unchanged: +20 ms latency for one step per handover, no throughput loss.

### Effect on the DDQN: none [code], [data]

- On every branch, `apply_penalty()` is called only by A3, CHO and SBGH (`git grep`).
- The penalized row is a copy. Check on the real trace: the shared table `LatencySum` did not change. A unit test
  also asserts that the input traces stay unchanged.
- The DDQN's own penalty code (`environment.py:386-395`) is not touched.
- Limit: the DDQN is stubbed in the smoke run, so it was not run end to end.

### Tests

- `test_utils.py`: `Latency` key reaches `LatencySum`; an unknown key raises `KeyError`. This replaces
  `test_apply_penalty_ignores_keys_not_in_connected_gnb`, which asserted the silent skip.
- A3 and CHO: exactly one +20 ms row per handover (trace 0 → 1 → 0); input traces unchanged.
- A3 pool call: a synchronous fake pool checks that each UE receives `penalty_dict`.
- Each new test failed before the fix. Full suite: 76 passed. New warnings: pandas `SettingWithCopyWarning` from the
  in-place write to the row copy (harmless here, see above).

### Smoke test (2 UEs × 1000 s), latch-fix run vs. latch + penalty run

`scripts/compare_runs.py` (output: `outputs/smoke-penalty/compare_vs_latch_fix.txt`):

| Algorithm | Handover rows | Rows with changed latency | Change | Decisions (`GNodeB`) | Score |
|---|---|---|---|---|---|
| A3 | 25 | 26 (25 handover rows + 1, see Bug 3) | +20.000 ms | identical | identical |
| CHO | 23 | 23 (all handover rows) | +20.000 ms | identical | identical |
| SBGH | 2 | 2 | +20.000 ms | identical | identical |
| ideal-SBGH | 2 | 2 | +20.000 ms | identical | identical |

Changed columns: only `Latency` (UE, gNB, scenario) and the gNB `ChannelDelay`. Throughput, packet loss and
handover counts are identical.

## Bug 3: A3 records a stale row after each A3 entry (fixed, see "Bug 3 fix" below)

- **Code [code]:** the A3-entry branch ends with `continue` (`simulator_3gpp.py:154`). This skips the refresh of
  `connected_gnb` at the end of the step. The next step records the previous step's row again (throughput, RSRP,
  latency), and the real data of that step is never recorded.
- **Evidence [data]:** rows identical to the previous row (same `GNodeB`, `Throughput`, `Rsrp`, `Distance`), 2 UEs:
  A3 2/19,996 unfixed, 25/19,996 after the latch fix. CHO and SBGH: 0.
- **Interaction with Bug 2:** if A3 triggers in the step right after a handover, the stale row is the penalized row,
  so the penalty is counted twice. This happened once (UE-1, t = 703.2–703.3 s, gNB 7 → 5 → 7 ping-pong).
- Note: `System Time` is the ns-3 wall clock in whole seconds, so repeated `System Time` values are normal.

### Bug 3 fix [code]

- **Intent kept:** the released code starts counting the TTT one step after the A3 trigger. The patch keeps
  that. It replaces `continue` with a flag `a3_entered_this_step` that skips only the TTT count in the trigger
  step (`if ttt_started and not a3_entered_this_step`). The `connected_gnb` update at the end of the step then runs.
- Not changed: the first-attach `continue` (A3 `:146`, CHO `:172`; once per UE at t = 0), the effective TTT of
  0.2 s, and the stale `connected_rsrp` during TTT. These are decision-level or one-off issues (see Open).
- This is a deviation from the released code. State it in the report.

### Tests

- Timing pin: A3 handover rows on two traces (slow 0 → 1 → 0: rows 14, 24; fast ping-pong: rows 14, 17).
  Passes before and after the patch, so the decisions are unchanged.
- Each serving-cell trace row is written exactly once (`System Time` of the test trace = step time). Failed before.
- Fast ping-pong: one +20 ms row per handover. Failed before (rows 14, 15, 17 penalized; 15 is the repeat).
- Full suite: 81 passed.

### Smoke test (2 UEs × 1000 s), penalty-fix run vs. Bug 3 run

`scripts/check_stale_rows.py` (output: `outputs/smoke-staterow/check_stale_rows.txt`) and `scripts/compare_runs.py`:

| Algorithm | Repeated rows | `GNodeB` (decisions) | Rows that changed | Score |
|---|---|---|---|---|
| A3 | 25 → 0 | identical | exactly the 25 formerly repeated rows | 92789.107 → 92789.265 (+0.0002 %) |
| CHO | 0 → 0 | identical | none (byte-identical) | identical |
| SBGH | 0 → 0 | identical | none (byte-identical) | identical |
| ideal-SBGH | 0 → 0 | identical | none (byte-identical) | identical |

- Handover counts and times are identical (A3 7 and 18, CHO 7 and 16).
- The running totals (`*Acc`) of A3 change in all later rows, because each is a running sum of a `*Diff` column.
  The check confirms that every `*Acc` change equals the running sum of the `*Diff` changes in the 25 rows.
- Example, UE-1: row 703.3 s now holds trace row 703.2 (RSRP −40.2941 dBm, before never written) without the
  second +20 ms.
- The first version of the row check failed (18,596 differing rows) because it also compared the running
  totals. This was a flaw of the check, fixed as above, and not of the patch.

## Merge with the DDQN line

Branch `integrate/fixes-and-ddqn`, merge commit `9d01d26` = `80278fb` (the three fixes) + `7cf5b10`
(`feat/ddqn-save-load`: DDQN fast path, paper schedule, `train_ddqn.py`, save/load). Merge base `afe4477`.
`main` was fast-forwarded to this branch on 2026-11-16 (no merge commit).

- No file is changed on both sides. The merged tree equals the `git merge-tree` dry run.
- `run_replay.py` (DDQN side) now reads `<dataset>/parameters.json`. Its values equal the built-in ones used in the
  smoke tests above (checked key by key; `nUEs` is set per run).
- The uncommitted edit in `experiments/2026-11-01/scripts/run_replay.py` ("run_replay" → "ay" in the usage line and
  two print strings) blocked the merge. It was stashed, then dropped as a mistake (user decision, 2026-11-13).
  `run_replay.py` now equals the committed version.

Checks on `9d01d26`:

| Check | Result |
|---|---|
| `tests/` (TF stubs) | 99 passed |
| `tests_tf/` (real TF, `experiments/2026-11-01/.venv-tf`) | 6 passed |
| Replay smoke, 2 UEs × 1000 s, vs. Bug 3 run (`outputs/smoke-merged`) | `results/` byte-identical |
| DDQN smoke, 3 UEs, 5 episodes, stride 100, seed 0 (`outputs/ddqn-smoke-merged`, 145 s) | `rewards.csv`, `scenario.csv`, `scenario-score.txt`, `ue-ideal/`, `ue-restricted/`, `gnb/` byte-identical to `experiments/2026-11-01/outputs/ddqn-smoke-3ue-5ep` |
| Same DDQN smoke on pre-merge `7cf5b10` (temporary worktree) | all non-PNG outputs byte-identical to the merge |
| Clean-state rerun after dropping the edit (`outputs/smoke-clean`, `outputs/ddqn-smoke-clean`) | replay: `results/` byte-identical to the Bug 3 run, handover counts unchanged, Bug 3 check PASS, wrapper prints `[run_replay]`; DDQN: byte-identical to the reference; no tracebacks |

The DDQN smoke prints 5 × `RuntimeWarning: invalid value encountered in scalar divide` at `occupation.py:35`
(queueing-delay formula). The pre-merge `7cf5b10` prints the same 5, so the warning is not from the merge. Its cause and
whether NaN values reach DDQN metrics are not checked (Open).

## Open

1. **First-attach repeat [code].** `continue` at A3 `:146` and CHO `:172`: once per UE, the UE shows as attached
   for one step with zero throughput, and the first trace row is not written. Recorded only.
2. **A3 timing [code].** During TTT, A3 compares against the serving RSRP saved at A3 entry (stale), and the
   target is the best neighbour at TTT expiry, not the cell that triggered A3. A handover executes 2 measurement
   steps after A3 entry, so the effective TTT is 0.2 s, not 0.1 s. Not changed here.
3. **A3 `Handovers` column [code].** A3 writes `handovers = True` (a flag that stays `True`), CHO writes a
   counter. No metric uses this column (`summarize.py` counts `GNodeB` changes). Not changed here.
4. **CHO FR2 TTT [code].** `simulate_user` defaults `TTT_FR2` to 2 × TTT, but `simulate_3gpp_cho_handover`
   passes 1 × TTT. The code comments say 2×. Not changed here.
5. Rerun the full N = 1…20 sweep (`experiments/2026-11-01/scripts/sweep.sh`) on `integrate/fixes-and-ddqn`
   (all three fixes). All earlier A3/CHO results and SBGH-vs-A3 gains are invalid.
6. ~~Stray "ay" edit in `run_replay.py`~~: dropped 2026-11-13.
7. **DDQN `RuntimeWarning` at `occupation.py:35` [data].** 5 times in the 3-UE DDQN smoke, before and after the merge.
   Find which input gives the invalid division, and whether NaN reaches DDQN latency metrics.

# 2026-11-13: A3/CHO handover fixes (latch, penalty)

Branches:
- Bug 1 (latch): `fix/a3-cho-handover-latch` (from `main` at `afe4477`), commit `1f0c11c`.
- Bug 2 (penalty): `fix/handover-penalty-latency` (stacked on `1f0c11c`). See the section "Bug 2" below.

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

## Bug 3 (found, not fixed): A3 records a stale row after each A3 entry

- **Code [code]:** the A3-entry branch ends with `continue` (`simulator_3gpp.py:154`). This skips the refresh of
  `connected_gnb` at the end of the step. The next step records the previous step's row again (throughput, RSRP,
  latency), and the real data of that step is never recorded.
- **Evidence [data]:** rows identical to the previous row (same `GNodeB`, `Throughput`, `Rsrp`, `Distance`), 2 UEs:
  A3 2/19,996 unfixed, 25/19,996 after the latch fix. CHO and SBGH: 0.
- **Interaction with Bug 2:** if A3 triggers in the step right after a handover, the stale row is the penalized row,
  so the penalty is counted twice. This happened once (UE-1, t = 703.2–703.3 s, gNB 7 → 5 → 7 ping-pong).
- **Not fixed here:** it changes A3 throughput records, so it needs its own before/after comparison.
- Note: `System Time` is the ns-3 wall clock in whole seconds, so repeated `System Time` values are normal.

## Open

1. Bug 3 above.
2. **A3 timing [code].** During TTT, A3 compares against the serving RSRP saved at A3 entry (stale), and the
   target is the best neighbour at TTT expiry, not the cell that triggered A3. A handover executes 2 measurement
   steps after A3 entry, so the effective TTT is 0.2 s, not 0.1 s. Not changed here.
3. **A3 `Handovers` column [code].** A3 writes `handovers = True` (a flag that stays `True`), CHO writes a
   counter. No metric uses this column (`summarize.py` counts `GNodeB` changes). Not changed here.
4. **CHO FR2 TTT [code].** `simulate_user` defaults `TTT_FR2` to 2 × TTT, but `simulate_3gpp_cho_handover`
   passes 1 × TTT. The code comments say 2×. Not changed here.
5. Rerun the full N = 1…20 sweep (`experiments/2026-11-01/scripts/sweep.sh`) with the fix. All earlier A3/CHO
   results and SBGH-vs-A3 gains are invalid.
6. `experiments/2026-11-01/scripts/run_replay.py` has an uncommitted change that replaced "run_replay" with "ay"
   in a docstring and two print strings. It looks accidental. Only strings changed, so the smoke run is not affected.

# 2026-11-13: A3/CHO one-handover latch fix

Branch: `fix/a3-cho-handover-latch` (from `main` at `afe4477`). Not committed yet.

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

## Open

1. **Handover penalty is never applied in A3/CHO [code].** `penalty_dict` uses the key `"Latency"`. The trace
   row has `LatencySum`, so `apply_penalty()` (`utils.py:40`) skips it. Unit-level check: latency stays at
   0.01 s at the handover step instead of 0.03 s. Handovers are free. Fix it on a separate branch, after we
   decide (a) the target column (`LatencySum` is a mean), (b) whether the interruption should also cost
   throughput, (c) how SBGH and DDQN use `penalty_dict` (not yet checked).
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

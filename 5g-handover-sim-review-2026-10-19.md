# gti-uvigo/5g-handover-sim: papers, questions answered, gaps (2026-10-19)

Repo: https://github.com/gti-uvigo/5g-handover-sim (9 stars, last commit 2026-08-31, MIT + GPL-2.0).
Sources read: the full OJCOMS paper (19 pp.) and the repo code (cloned at commit of 2026-08-31).
Tags: [paper] = stated in the paper, [code] = checked in the repo, [ours] = my inference.

## 1. What came out of this simulator

| # | Output | Who | Status |
|---|--------|-----|--------|
| 1 | Rúa-Estévez, Fondo-Ferreiro, Gil-Castiñeira, González-Castaño, "Intelligent Handover Solutions for Heterogeneous B5G Cellular Networks: Proposals and Full-Stack Evaluation", IEEE OJCOMS vol. 7, 2026, doi:10.1109/OJCOMS.2025.3649168 (open access) | U. Vigo (GTI) | The only paper by the authors that uses the simulator |
| 2 | Software: Zenodo 10.5281/zenodo.15772613 (v1.0 Jun 2025 to v1.2 Jan 2026) | U. Vigo | Code archive |
| 3 | Dataset: "Dataset for 5G HetNet Handover Evaluation", Zenodo 10.5281/zenodo.22251564 (Sep 2026, CC BY 4.0). 20 UEs × 8 gNBs, 1,000 s at 0.1 s | U. Vigo | Pre-computed traces; `parameters.json` was not kept |
| 4 | Cakir, Erturk, Ozdem, Canberk, "Digital Twin-Assisted Handover Scheme for Mobile Networks Using Generative AI", IEEE TNSM vol. 23, 2026, doi:10.1109/TNSM.2026.3690572 | ITU Istanbul | **Likely** built on it: it cites #1, uses "ns-3/5G-LENA trace generation and replay-based policy analysis", and the first author committed CHO/Docker fixes to this repo in Mar 2026. Full text not read |

The same first author's other papers (FANET simulator, CAMAD 2024; slicing for automotive, Eng. Reports 2025) do not use this simulator.

## 2. Paper #1: what they did

**Problem [paper].** In an FR1 macro + FR2 mmWave HetNet, the standard A3 handover picks the cell with the strongest signal. The macro usually wins on signal strength even when the mmWave cell could deliver far more data. Also, ns-3/5G-LENA cannot simulate custom handover algorithms.

**Contribution 1: the "metasimulator" [paper + code].**
- They run one ns-3 simulation for every (UE, gNB) pair, with each run containing a single UE attached to a single gNB for the whole time. With u UEs and g gNBs, that is u·g runs.
- Python then "stitches" these traces together. For each time slot it uses the trace of whichever gNB the algorithm chose.
- Multi-user effects are added afterwards with an analytic model. Each gNB is an M/D/1 queue. Load ρ = n·(UE bandwidth)/(gNB bandwidth). When ρ > 1, throughput is scaled by 1/ρ and the excess is counted as dropped packets.
- A handover adds a penalty for a short time. In the code the default is +20 ms latency only.

**Contribution 2: two handover algorithms [paper].**
- **SBGH (heuristic):** score = (UE bandwidth / 400 MHz) × p(RSRP), where p maps −100…−80 dBm to 0…1. Only cells that still have room, (n+1)·β_ue < β_gNB, are considered. A handover happens if the best score exceeds the current score × 1.25.
- **Multi-agent DDQN:** one agent per UE. The state is the serving cell ID, the quantized RSRP of every cell, and the quantized load of every cell at t−1. The reward is normalized throughput, or −1 if the chosen cell saturates. The network can refuse a handover into a full cell. Training is 900 offline episodes, followed by online learning while it runs.

**Setup [paper].**
- Indoor open office of 800×400 m: 6 FR2 micro cells (28 GHz, 23 dBm) and 2 FR1 macros (3.5 GHz, 53 dBm).
- 1–20 UEs walk corner to corner at 1–2 m/s.
- Baselines are Rel-15 A3 and Rel-16 CHO.

## 3. Questions they answered (and the answers)

| Question | Answer [paper] |
|---|---|
| Can you evaluate arbitrary handover policies on a full-stack 5G simulator that has no handover support? | Yes, by stitching per-(UE, gNB) runs plus a load model |
| Does a load- and bandwidth-aware rule beat signal-strength A3 in an FR1/FR2 HetNet? | Yes. At 20 UEs, throughput is +65% (SBGH) and +59% (DDQN). Loss is <0.031% vs ~40% for A3/CHO. Latency is <21/37 ms vs >500 ms |
| Does Rel-16 CHO fix it? | No. It is worse than A3 at ≤3 UEs, briefly good at 7–9 UEs, then collapses to the A3 level |
| Heuristic or RL in a normal network? | The heuristic. SBGH ≈ DDQN up to 13 UEs, after which DDQN degrades ("agents must converge to a common policy") |
| What happens when two mmWave cells silently fail (backhaul fault)? | DDQN learns to avoid them. SBGH keeps sending UEs there, but its load cap limits the damage |
| What if the fault starts mid-run (t = 300 s)? | DDQN is worse than A3 for ~150 s, then recovers. At the end it is +160% vs SBGH and +612% vs A3 (single run, 10 UEs). The authors say the adaptation time exceeds the simulation and needs more study |

## 4. Weak spots (where you could improve)

### A. Evaluation design. This is where your leakage-aware angle fits.
1. **The RL agent is trained and tested on the same traces [paper + code].** It is trained on a 1-in-100 subsample of the *same* scenario and mobility trace, then evaluated on the full trace, and it keeps learning during evaluation. `simulator_gti_dqn.py` hard-codes `train = 1`, runs 900 episodes, and then does one evaluation pass on the same `simDataframes`. There are no held-out mobility patterns, seeds, or layouts.
2. **There is one mobility realization [paper].** "The exact movement pattern was the same for all experiments." The delayed-malfunction result is a single run. No confidence intervals or seeds are reported.
3. **CORRECTION (later on 2026-10-19, checked on the Zenodo traces): the point below does not hold for the released traces.** A mmWave cell is the strongest cell in 85% of samples, and in a smoke test A3 served phones on mmWave cells. The gain is more likely from load awareness (avoiding saturation), which is also what the paper says. The original point, kept for the record: **The headline gain partly comes from a weak baseline [paper + code + ours].**
   - The macro transmits at 53 dBm and the micros at 23 dBm. At 28 GHz the micros also have ~18 dB more path loss than at 3.5 GHz at the same distance. So RSRP-max A3 rarely picks a mmWave cell. The paper itself says A3 "tends to connect more UEs to the FR1 macrocell".
   - The default margin is also large: hysteresis 5 dB + offset 3 dB = 8 dB [code defaults].
   - Real networks steer UEs to FR2 with per-frequency offsets, A4/A5 inter-frequency events, or carrier aggregation / dual connectivity. The paper explicitly leaves DC out.
   - Missing baselines: A3 with a tuned per-band offset; A5 with a load threshold; "max expected rate"; and SBGH *without* the load filter, to separate "use the mmWave" from "avoid saturation".
4. **Handover counts and ping-pong are not reported** as results. Only throughput, latency, and loss are. The released handover cost is +20 ms latency with no throughput interruption [code default], so frequent switching is nearly free. That favors aggressive policies.
5. **SBGH was tuned by grid search on the evaluation scenario [paper].**

### B. Modeling. These limit what the simulator can claim to be "full-stack".
1. **Each UE is simulated alone with one gNB.** There is no inter-UE scheduling contention and no realistic inter-cell interference in the PHY. The paper justifies this with ICIC, OFDMA, and narrow beams (its Eq. 4). Multi-user effects come only from the M/D/1 load formula. [paper + code]
2. **Shadowing is disabled** (`ShadowingEnabled=false`) and ideal direct-path beamforming is used [code]. There is no FR2 body/human blockage, which is the main reason mmWave handover is hard.
3. **The load model is "bandwidth slots".** Every UE is assumed to fill its full allocation (a constant offered rate; the code default bitRate is 380 Mbps). The real channel quality of each user is not part of the load.
4. **The handover procedure is not modeled** (RACH, failure, RLF). So handover failure, which CHO is *designed* to reduce, cannot show up in the results.

### C. Engineering and reproducibility
- The Zenodo dataset lost its `parameters.json`, so the exact generation settings are unknown.
- The DDQN uses fixed episodes, and the train flag is hard-coded. Evaluation does not freeze the policy, and there is no separate test split.

## 5. Improvement ideas, ranked for a 7-month MS project [ours]

1. **Honest re-evaluation (lowest cost, clear novelty).** Train the DDQN on mobility seeds A and test it on seeds B and on a new layout. Add the missing baselines (tuned per-band A3/A5, max-rate, SBGH-without-load-filter, plus an oracle "best association each slot" upper bound). Report HO count, ping-pong, and CIs over ≥10 seeds. Expected finding: much of the +65% comes from "use mmWave" rather than "intelligence", and the DDQN gap may shrink or flip off-trace. This continues the leakage-aware line of your Vienna/Lumos5G work, and it **extends** rather than repeats their work.
2. **Realism knobs.** Turn on shadowing and FR2 blockage, add a throughput interruption at handover, and model handover failure. Then re-ask their questions: do the rankings survive?
3. **Sim-to-real sanity check against Vienna.** Compare the simulator's handover statistics with the real Vienna drive statistics (time between handovers, the 20%-within-3 s fast-repeat rate, intra- vs inter-frequency share). Caveat: Vienna logs only what the serving cell delivered, so you cannot replay *counterfactual* "what if I had picked cell B" throughput. That counterfactual table is exactly what this simulator gives you and real data does not.
4. **Agent angle (fits your agentic-AI interest).** The authors list "LLM-based methods" and hybrid heuristic+RL as future work [paper]. An LLM that tunes SBGH/A3 parameters per scenario, graded on held-out seeds, is a cheap hybrid. Do it only after #1, otherwise it inherits the same evaluation flaws.

Practical note: the full pipeline is ns-3.48 + 5G-LENA 5.1 in Docker. u·g ns-3 runs per configuration (20×8 = 160) are cheap. The released Zenodo traces let you start on #1 without running ns-3 at all.

## Addendum 2026-11-01: baseline bug found while running the full workflow
See `experiments/2026-11-01/README.md` ("Discrepancies"). [code] In `simulator_3gpp.py` (A3) and
`simulator_3gpp_rel16.py` (CHO), `handover_started` is set to True at the first handover and never reset, and it
gates every new event, so each UE can hand over at most once. The same code is in Zenodo v1.0.0, which the paper
cites as its methodology. [data] On the Zenodo traces A3 stays on one cell while a neighbour is > 8 dB stronger in
70–80 % of samples. [ours] The paper's A3/CHO baselines were probably crippled the same way, so the +65 % SBGH
gain is likely overstated. Not yet quantified (next step 1 in that README). Also: CHO FR2 TTT is 100 ms in code vs
200 ms in Table 6; SBGH "handover interval 10 s" has no counterpart in code. DDQN weights are not published anywhere.

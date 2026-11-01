# Dataset for 5G HetNet Handover Evaluation

This dataset contains raw network-level simulation traces generated with the [End-to-end Handover Simulator for 5G Heterogeneous Network Environments](https://github.com/gti-uvigo/5g-handover-sim), based on ns-3 3.48 and 5G-LENA 5.1.

The dataset provides per-UE/per-gNB PHY/MAC-level traces produced by the simulator's network-level layer. These traces were generated once and can subsequently be reused as input to the simulator's high-level handover-algorithm evaluation stage, avoiding repeated ns-3 executions.

The dataset can be used to evaluate handover algorithms such as 3GPP A3, 3GPP Conditional Handover (CHO), Score-Based Greedy Handover (SBGH), and Multi-Agent Double Deep Q-Network (DDQN), as well as for other research on 5G heterogeneous network mobility, RSRP dynamics, and handover triggering.

## Provenance

The traces were generated using the `5g-handover-sim` simulator with the repository's default scenario (`sc.txt`) and waypoint (`wp.txt`) files:

```bash
python3 main.py --simTime 1000 --nUEs 20
```

The following parameters are those passed to the ns-3 network-level simulator (`network-simulator/sim.cc`) and therefore directly affect the generated traces. All parameters were left at their documented default values except for `simTime`, which was set to 1000 seconds.

| ns-3 parameter | Value | Description |
|---|---|---|
| `simTime` | 1000 s | Simulation duration |
| `gnb` | 0–7 | gNodeB index; one ns-3 run per UE-gNB pair |
| `sc` | Default `sc.txt` | Scenario definition file |
| `wp` | Default `wp.txt` | Waypoints file |
| `seed` | `1234 + ue_id` | RNG seed, offset per UE |
| `int` | 0.1 s (100000 µs) | Trace sampling interval |
| `packetSize` | 1000 B | UDP packet size |
| `bitRate` | 380,000,000 bit/s | UDP traffic bitrate |
| `MaxPackets` | 0 | Unlimited packets per flow |
| `errorModel` | `ns3::NrEesmCcT1` | ns-3 PHY error model |

The `nUEs` parameter and handover-algorithm parameters (`Hys`, `A3Offset`, `ttt`, `NrMeasureInt`, `HOInterval`, `alpha`, and `beta`) are consumed exclusively by the simulator's high-level Python stage and do not affect the raw network-level traces.

For this dataset, `nUEs=20` results in one ns-3 execution per UE-gNB pair, for a total of:

```text
20 UEs × 8 gNodeBs = 160 ns-3 simulation runs
```

**Note:** The automatically generated `parameters.json` snapshot was not retained alongside the traces. The parameter values listed above correspond to the exact generation command and the simulator's documented defaults at the time of generation.

## Scenario Topology

The dataset uses the default `sc.txt` scenario, corresponding to the same area, frequency bands, and gNodeB deployment used in the associated publication.

### Simulation Area

- Area: 800 m × 400 m
- X coordinates: −400 to 400 m
- Y coordinates: −200 to 200 m

### Frequency Bands

| Band | Frequency range | UE bandwidth | gNB bandwidth |
|---|---|---|---|
| Band 0 | 3.5 GHz, FR1 | 20 MHz | 400 MHz |
| Band 1 | 28 GHz, FR2/mmWave | 100 MHz | 400 MHz |

### gNodeB Deployment

The scenario contains eight gNodeBs:

- **gNBs 0–5:** Micro cells operating at 28 GHz (FR2/mmWave), with isotropic antennas and 23 dBm transmit power. They are deployed in a 3 × 2 grid with:
  - X ∈ {−200, 0, 200} m
  - Y ∈ {−50, 50} m

- **gNBs 6–7:** Macro cells operating at 3.5 GHz (FR1), with hexagonal antennas and 53 dBm transmit power, located at:
  - (0, 150) m
  - (0, −150) m

## Mobility Model

UE mobility is defined through the default `wp.txt` waypoint file and implemented using `ConstantVelocityMobilityModel` in `network-simulator/sim.cc`.

Because the waypoint file is present, this mobility model is used instead of the simulator's random-walk fallback. Consequently, the `speed` and `trayectoryTime` parameters do not affect this dataset.

Each UE:

1. Starts at one of the predefined random spawn points with IDs 0, 2, 5, or 6.
2. Selects a different spawn point as its next destination.
3. Follows the predefined `LEGAL_PATHS` route between the origin and destination.
4. Traverses intermediate waypoints among the seven defined waypoint locations.
5. Moves leg by leg with a speed resampled every sampling interval (0.1 s).

The instantaneous UE speed is uniformly sampled from the `SPEED_INTERVAL` defined in `wp.txt`:

```text
1–2 m/s
```

Therefore, UE speed is not constant.

A waypoint is considered reached when the UE is within the configured `tolerance` of 1.0 m.

## Directory Structure

The dataset is organized as:

```text
<ue_id>/<gnb_id>/traces.csv
```

where:

- `ue_id`: 0–19, corresponding to 20 simulated UEs.
- `gnb_id`: 0–7, corresponding to the eight gNodeBs in the scenario.

The dataset contains:

- 160 CSV trace files.
- 20 UE instances × 8 gNodeBs.
- Approximately 221 MB uncompressed.
- 10,000 samples per trace.
- A sampling interval of 0.1 s.
- A simulation duration of 1000 s per trace.

## CSV Format

Each `traces.csv` file contains the following columns:

| Column | Description |
|---|---|
| `Time` | Simulation time (s) |
| `TxBytes` / `TxPackets` | Cumulative bytes and packets transmitted by the UE on the flow towards the corresponding gNodeB |
| `RxBytes` / `RxPackets` | Cumulative bytes and packets received on that flow |
| `LatencySum` | Cumulative sum of per-packet latency (s). Divide by `RxPackets` to obtain average latency |
| `LatencyLast` | Latency of the most recently received packet (s) |
| `JitterSum` | Cumulative sum of packet jitter (s) |
| `LostPackets` | Cumulative number of lost packets |
| `Distance` | UE-gNB distance (m) |
| `Rsrp` | Reference Signal Received Power (RSRP) from the corresponding gNodeB (dBm) |
| `UE Position` | UE coordinates encoded as `x:y:z` (m) |
| `System Time` | Wall-clock timestamp when the sample was logged; this is a simulation-run artifact and is not simulation-relevant |

## Reuse

The traces can be reused as input to the simulator's high-level handover evaluation stage, skipping the network-level ns-3 simulation:

```bash
python3 main.py --trace /path/to/this/dataset/<ue_id> --nUEs 20
```

The high-level evaluation stage can then be used to execute and compare different handover algorithms over the same underlying network traces.

For full usage instructions, algorithm descriptions, and information about the CSV/JSON output generated by the handover evaluation stage, see the [5g-handover-sim repository](https://github.com/gti-uvigo/5g-handover-sim).

## Acknowledgments

Thanks to all contributors to the [5g-handover-sim](https://github.com/gti-uvigo/5g-handover-sim) repository used to generate this dataset, in addition to the authors listed in `CITATION.cff`.

## License

This dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. See the included `LICENSE` file for details.

## Citation

If you use this dataset, please cite the dataset itself, together with the simulator software and the associated publication.

**Software**

Rúa-Estévez, J. M., Fondo-Ferreiro, P., Gil-Castiñeira, F., & González-Castaño, F. J. (2026). *End-to-end Handover Simulator for 5G Heterogeneous Network Environments* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.18313308

**Associated publication**

Rúa-Estévez, J. M., Fondo-Ferreiro, P., Gil-Castiñeira, F., & González-Castaño, F. J. (2026). *Intelligent Handover Solutions for Heterogeneous B5G Cellular Networks: Proposals and Full-Stack Evaluation*. IEEE Open Journal of the Communications Society, 7, 1–19. https://doi.org/10.1109/OJCOMS.2025.3649168
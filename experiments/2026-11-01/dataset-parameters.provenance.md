# Provenance of parameters.json

Rebuilt by `experiments/2026-11-01/scripts/make_parameters_json.py` for `python3 main.py --simTime 1000 --nUEs 20`.

| Key | Value | Source |
|---|---|---|
| `debug` | `false` | main.py default (--logging 0) |
| `simTime` | `1000.0` | derived from traces: last Time = 1000.0 s; all 160 traces share one 10000-row Time grid |
| `max_packets` | `0` | derived from traces: every trace still transmits in its last interval (unlimited) |
| `seed` | `1234` | main.py default; per-UE ns-3 seed is 1234 + ue (dataset README; trajectories replayed exactly on 2026-10-19) |
| `nUEs` | `20` | derived from traces: 20 UE folders, each with 8 gNB traces |
| `interval` | `0.1` | derived from traces: constant Time step 0.1 s |
| `errorModel` | `"ns3::NrEesmCcT1"` | main.py default; dataset README provenance table |
| `tolerance` | `1` | main.py default; dataset README provenance table |
| `Hys` | `5` | main.py default; Python replay only, not recoverable from traces. NOTE: in --trace mode main.py reads Hys, A3Offset, NrMeasureInt from this file, not from the CLI |
| `NrMeasureInt` | `0.1` | main.py default; Python replay only, not recoverable from traces. NOTE: in --trace mode main.py reads Hys, A3Offset, NrMeasureInt from this file, not from the CLI |
| `A3Offset` | `3` | main.py default; Python replay only, not recoverable from traces. NOTE: in --trace mode main.py reads Hys, A3Offset, NrMeasureInt from this file, not from the CLI |
| `packetSize` | `1000` | derived from traces: TxBytes/TxPackets = 1028 B in every trace, minus 28 B UDP/IPv4 header |
| `bitRate` | `380000000.0` | derived from traces: median 47500 packets/s in every trace x 1000 B x 8 |
| `timeToTrigger` | `0.1` | main.py default; Python replay only, not recoverable from traces. NOTE: in --trace mode main.py reads Hys, A3Offset, NrMeasureInt from this file, not from the CLI |
| `speed` | `10.0` | main.py default; unused by ns-3 when a waypoints file is given (dataset README) |
| `trayectoryTime` | `5.0` | main.py default; unused by ns-3 when a waypoints file is given (dataset README) |

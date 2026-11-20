# Research Workspace

This directory is a research workspace organized by purpose rather than by acquisition history.

## Workspace map

| Directory | Contents | Version-control policy |
|---|---|---|
| `5g-handover-sim/` | Primary active simulator | Vendored from upstream `ed7d43c`; tracked by this repository |
| `dataset-5g-hetnet-handover-evaluation/` | Primary active dataset | Documentation is tracked; raw data is ignored |
| `experiments/` | Dated experiments | `README.md` and `scripts/` are tracked; outputs and logs are ignored |

Papers, administrative forms, review notes, implementation plans, and the graphify index are kept locally and are not committed.

## Main project

[`5g-handover-sim/`](5g-handover-sim/) is the active 5G handover simulator. It is vendored from upstream commit `ed7d43c`. Its own `.git` directory was removed on 2026-11-01, so this repository tracks it. Changes to it are made on named branches of this repository.

The simulator has two layers:

1. `network-simulator/` runs the ns-3/5G-LENA network simulation.
2. `handover-simulator/` replays traces and evaluates handover algorithms.

See the project's [README](5g-handover-sim/readme.md) and [architecture documentation](5g-handover-sim/docs/architecture.md) for project-specific details.

## Experiments

Each dated experiment folder keeps its notes, scripts, and outputs together:

```text
experiments/2026-10-19/
├── README.md
├── scripts/
└── outputs/
```

The `README.md` and `scripts/` are committed, so every result can be regenerated. The `outputs/` folder, build logs, and `*.log` files are ignored.

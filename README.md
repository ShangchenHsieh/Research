# Research Workspace

This directory is a research workspace organized by purpose rather than by acquisition history.

## Workspace map

| Directory | Contents | Version-control policy |
|---|---|---|
| `5g-handover-sim/` | Primary active simulator | Vendored from upstream `ed7d43c`; tracked by this repository |
| `dataset-5g-hetnet-handover-evaluation/` | Primary active dataset | Documentation may be tracked; raw data is ignored |
| `datasets/legacy/` | Older or exploratory datasets | Kept for reference; raw data is ignored |
| `experiments/` | Dated scripts, benchmarks, logs, and generated results | Reproducibility artifacts are kept locally and ignored |
| `literature/` | Survey and technical literature | Papers are intentionally not committed |
| `forms/` | Administrative and personal documents | Not committed |
| `reviews/` | Research reviews and analysis notes | Workspace-level notes may be committed |

## Main project

[`5g-handover-sim/`](5g-handover-sim/) is the active 5G handover simulator. It was cloned from another repository and is intentionally preserved as an independent repository; its internal structure is not managed by this workspace repository.

The simulator has two layers:

1. `network-simulator/` runs the ns-3/5G-LENA network simulation.
2. `handover-simulator/` replays traces and evaluates handover algorithms.

See the project's [README](5g-handover-sim/README.md) and [architecture documentation](5g-handover-sim/docs/architecture.md) for project-specific details.

## Experiments

The dated experiment area keeps helper scripts, build notes, and outputs together:

```text
experiments/2026-10-19/
├── README.md
├── scripts/
└── outputs/
```

Generated data, papers, forms, and the graphify index are excluded from the workspace Git history by design.

Literature is split into:

- `literature/survey/` — broad surveys, reviews, and overview papers.
- `literature/technical/` — concrete methods, datasets, systems, and focused evaluations.

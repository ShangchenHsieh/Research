#!/usr/bin/env python3
"""List the output files that go to the results branch on GitHub. Everything else stays in the tarball.

Kept: CSV results, Markdown summaries, PNG plots, run manifests (JSON/TXT), small logs, Slurm logs,
the summary.
Left out: network weights and agent state (train_results/, after_eval/, *.h5, *.keras, *.pkl, *.npy),
per-interval time series (ue-restricted/, ue-ideal/, gnb/, scores/), traces (traces.csv), the per-step
DDQN log (train_ddqn.log.gz), archives, and any file above --max-file-mb. All of it is in the tarball.

Writes the relative paths (one per line) to --list and a short report to stdout.
Exit 1 if the selection is larger than --max-total-mb.

Usage: python select_for_git.py --outputs <exp>/outputs --list <file> [--max-file-mb 25] [--max-total-mb 600]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

KEEP_SUFFIXES = {".csv", ".md", ".png", ".json", ".txt", ".sha256", ".log", ".out", ".env"}
DROP_DIRS = {"train_results", "after_eval", "ue-restricted", "ue-ideal", "gnb", "scores"}
DROP_NAMES = {"traces.csv", "train_ddqn.log", "train_ddqn.log.gz"}
DROP_SUFFIXES = {".h5", ".keras", ".pkl", ".npy", ".npz", ".gz", ".tar"}


def reason(rel: Path, size_mb: float, max_file_mb: float) -> str | None:
    """None = keep; otherwise why the file is left out."""
    parts = set(rel.parts[:-1])
    if parts & DROP_DIRS:
        return "weights/time series"
    if rel.name in DROP_NAMES:
        return "raw trace/step log"
    if rel.suffix in DROP_SUFFIXES or rel.name.endswith(".tar.gz"):
        return "binary/archive"
    if rel.suffix not in KEEP_SUFFIXES:
        return f"type {rel.suffix or '(none)'}"
    if size_mb > max_file_mb:
        return f"> {max_file_mb:g} MB"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--max-file-mb", type=float, default=25)
    ap.add_argument("--max-total-mb", type=float, default=600)
    a = ap.parse_args()

    keep: list[str] = []
    total = 0.0
    dropped: Counter[str] = Counter()
    dropped_mb: Counter[str] = Counter()
    for f in sorted(p for p in a.outputs.rglob("*") if p.is_file()):
        rel = f.relative_to(a.outputs)
        mb = f.stat().st_size / 2**20
        r = reason(rel, mb, a.max_file_mb)
        if r is None:
            keep.append(str(rel))
            total += mb
        else:
            dropped[r] += 1
            dropped_mb[r] += mb
    a.list.write_text("\n".join(keep) + "\n")
    print(f"[select] keep {len(keep)} files, {total:.1f} MB")
    for r, n in dropped.most_common():
        print(f"[select] leave out {n} files ({dropped_mb[r]:.1f} MB): {r}")
    if total > a.max_total_mb:
        print(f"[select] selection {total:.1f} MB > limit {a.max_total_mb:g} MB; not publishing", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

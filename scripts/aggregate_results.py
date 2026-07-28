"""Milestone-8 reproducibility script: (re-)aggregate an experiment batch.

A thin, scriptable, importable twin of the ``forest-acoustics aggregate``
CLI command (see :mod:`forest_acoustics.cli`): given the output directory of
a previously-executed experiment batch (i.e. one that already has
``scenario_table.parquet`` and a ``cells/`` directory, as produced by
:func:`forest_acoustics.experiments.run_experiment` or
:mod:`scripts.run_experiment`), (re-)computes
``replication_metrics.parquet``, ``aggregated_metrics.parquet``, and
``platform_comparison.parquet`` via
:func:`forest_acoustics.experiments.aggregate_experiment`.

Useful for re-running aggregation with a different ``--primary-metric`` /
``--lower-is-better`` choice without re-executing any simulation.

Usage::

    python scripts/aggregate_results.py results/priority1_pilot
    python scripts/aggregate_results.py results/priority3_ablation \\
        --primary-metric occupancy_rmse --lower-is-better
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forest_acoustics.experiments import aggregate_experiment


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="(Re-)aggregate an experiment batch's per-cell metrics.",
    )
    parser.add_argument(
        "output_dir",
        help="Experiment output directory (must contain scenario_table.parquet and cells/).",
    )
    parser.add_argument(
        "--primary-metric",
        default="richness_recall",
        help="Ecological metric used for the platform-comparison table (default: %(default)s).",
    )
    parser.add_argument(
        "--lower-is-better",
        action="store_true",
        help="Treat lower --primary-metric values as better (e.g. an error metric).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """(Re-)aggregate an existing experiment output directory.

    Returns:
        0 on success, 1 if `output_dir` is not a valid experiment directory
        or aggregation raises.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    if not (output_dir / "scenario_table.parquet").is_file() or not (output_dir / "cells").is_dir():
        print(
            "ERROR: not an experiment output directory "
            f"(missing scenario_table.parquet or cells/): {output_dir}",
            file=sys.stderr,
        )
        return 1

    try:
        aggregate_experiment(
            output_dir,
            primary_metric=args.primary_metric,
            higher_is_better=not args.lower_is_better,
        )
    except Exception as exc:  # noqa: BLE001 -- report cleanly, never a bare traceback
        print(f"ERROR: aggregation failed: {exc}", file=sys.stderr)
        return 1

    for name in (
        "replication_metrics.parquet",
        "aggregated_metrics.parquet",
        "platform_comparison.parquet",
    ):
        print(str(output_dir / name))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

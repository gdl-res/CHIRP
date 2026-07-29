"""Milestone-8 reproducibility script: run one experiment manifest end to end.

A thin, scriptable, importable twin of the ``forest-acoustics run-experiment``
CLI command (see :mod:`forest_acoustics.cli`): it loads an
:class:`~forest_acoustics.config.ExperimentManifest` YAML file, executes its
full scenario matrix via
:func:`forest_acoustics.experiments.run_experiment`, and then aggregates the
per-cell results via
:func:`forest_acoustics.experiments.aggregate_experiment`. It exists so that
experiment batches can be launched from a plain ``python`` invocation (e.g.
from :mod:`scripts.reproduce_pilots` equivalents, cron jobs, or other
tooling) without going through the installed console-script entry point, and
so the same logic is directly unit-testable as a Python function
(:func:`main`) rather than only through :class:`click.testing.CliRunner`.

No new scientific logic lives here -- every code path delegates to
:mod:`forest_acoustics.experiments`.

Usage::

    python scripts/run_experiment.py configs/experiments/priority1_pilot.yaml
    python scripts/run_experiment.py configs/experiments/priority1_pilot.yaml \\
        --output-dir results/priority1_pilot --primary-metric occupancy_rmse \\
        --lower-is-better
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from forest_acoustics.experiments import (
    aggregate_experiment,
    load_experiment_manifest,
    prune_cells,
    run_experiment,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Execute an experiment manifest's full scenario matrix and aggregate its results."
        ),
    )
    parser.add_argument(
        "manifest_path",
        help="Path to an ExperimentManifest YAML file (e.g. priority1_pilot.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Destination directory for the batch (defaults to the manifest's output_dir).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted batch: skip cells already recorded in checkpoint.json.",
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
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Worker processes (clamped to CPU count); deterministic (default: %(default)s).",
    )
    parser.add_argument(
        "--prune-cells",
        action="store_true",
        help="After aggregation, delete per-cell cells/<id>/ subdirectories to save disk.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load, run, and aggregate one experiment manifest.

    Returns:
        0 on success, 1 if the manifest fails to load or the batch raises.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        manifest = load_experiment_manifest(args.manifest_path)
    except Exception as exc:  # noqa: BLE001 -- report cleanly, never a bare traceback
        print(f"ERROR: failed to load manifest {args.manifest_path!r}: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded manifest {args.manifest_path!r} (name={manifest.name!r}).")
    print(f"Running experiment (resume={args.resume}) ...")

    try:
        result_dir = run_experiment(
            manifest, output_dir=args.output_dir, resume=args.resume, jobs=args.jobs
        )
        aggregate_experiment(
            result_dir,
            primary_metric=args.primary_metric,
            higher_is_better=not args.lower_is_better,
        )
        if args.prune_cells:
            n_removed = prune_cells(result_dir)
            print(f"pruned {n_removed} per-cell directories")
    except Exception as exc:  # noqa: BLE001 -- report cleanly, never a bare traceback
        print(f"ERROR: experiment run failed: {exc}", file=sys.stderr)
        return 1

    manifest_json_path = Path(result_dir) / "manifest.json"
    n_scenarios = n_completed = n_failed = "?"
    if manifest_json_path.is_file():
        import json

        with manifest_json_path.open(encoding="utf-8") as f:
            info = json.load(f)
        n_scenarios = info.get("n_scenarios", "?")
        n_completed = info.get("n_completed", "?")
        n_failed = info.get("n_failed", "?")

    print(f"output_dir: {result_dir}")
    print(f"scenarios={n_scenarios} completed={n_completed} failed={n_failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

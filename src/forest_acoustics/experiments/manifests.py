"""Experiment-manifest loading helpers.

Thin convenience wrapper kept separate from
:mod:`forest_acoustics.experiments.matrix` so that later runner/aggregation
subagents can depend on manifest *loading* without pulling in the
scenario-matrix expansion logic, and vice versa.
"""

from __future__ import annotations

from pathlib import Path

from forest_acoustics.config import ExperimentManifest

__all__ = ["load_experiment_manifest"]


def load_experiment_manifest(path: str | Path) -> ExperimentManifest:
    """Load and validate an experiment manifest YAML file.

    Thin wrapper over :meth:`ExperimentManifest.from_yaml`.
    """
    return ExperimentManifest.from_yaml(path)

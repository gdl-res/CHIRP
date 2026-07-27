"""Scenario matrices, replication, execution, and result aggregation."""

from forest_acoustics.config import ExperimentManifest

from .aggregation import (
    ECOLOGICAL_METRICS,
    aggregate_experiment,
    aggregate_metrics,
    collect_replication_metrics,
    platform_comparison,
)
from .manifests import load_experiment_manifest
from .matrix import ScenarioCell, generate_scenarios, scenario_factor_columns
from .runner import experiment_platform, run_experiment

__all__ = [
    "ECOLOGICAL_METRICS",
    "ExperimentManifest",
    "ScenarioCell",
    "aggregate_experiment",
    "aggregate_metrics",
    "collect_replication_metrics",
    "experiment_platform",
    "generate_scenarios",
    "load_experiment_manifest",
    "platform_comparison",
    "run_experiment",
    "scenario_factor_columns",
]

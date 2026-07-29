"""Scenario matrices, replication, execution, and result aggregation."""

from forest_acoustics.config import ExperimentManifest

from .ablation import ablation_summary, factorial_effects
from .aggregation import (
    ECOLOGICAL_METRICS,
    aggregate_experiment,
    aggregate_metrics,
    collect_replication_metrics,
    platform_comparison,
    prune_cells,
)
from .manifests import load_experiment_manifest
from .matrix import (
    ScenarioCell,
    assign_priority_ids,
    factor_code_columns,
    generate_scenarios,
    scenario_factor_columns,
)
from .robustness import ranking_stability, robustness_summary, stability_fraction
from .runner import experiment_platform, run_experiment
from .sensitivity import SobolResult, analyze_sobol, sobol_indices, sobol_sample

__all__ = [
    "ECOLOGICAL_METRICS",
    "ExperimentManifest",
    "ScenarioCell",
    "SobolResult",
    "ablation_summary",
    "aggregate_experiment",
    "aggregate_metrics",
    "analyze_sobol",
    "collect_replication_metrics",
    "experiment_platform",
    "factorial_effects",
    "assign_priority_ids",
    "factor_code_columns",
    "generate_scenarios",
    "load_experiment_manifest",
    "platform_comparison",
    "prune_cells",
    "ranking_stability",
    "robustness_summary",
    "run_experiment",
    "scenario_factor_columns",
    "sobol_indices",
    "sobol_sample",
    "stability_fraction",
]

"""Swapping the propagation *structure* in the corrected pipeline (WP7).

Corrective plan section 14.4: ranking stability must be testable across two
genuinely different propagation formulations, not just two coefficient regimes.
This checks the swap is wired end to end and is a real structural change.
"""

from __future__ import annotations

import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey_v2 import run_survey_v2
from forest_acoustics.simulation.truth import build_latent_truth

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}


def make_config(vegetation_path_model: str, **acoustics: object) -> RunConfig:
    base = {
        "simulation": {"duration_s": 86400, "replications": 1, "master_seed": 20260803},
        "environment": {"width_m": 600, "height_m": 600, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            name: {"enabled": True, "config": path}
            for name, path in PLATFORM_CONFIGS.items()
        },
        "acoustics": {
            # A vegetation coefficient large enough that the path model matters.
            "veg_attenuation_db_per_m": 0.02,
            "vegetation_path_model": vegetation_path_model,
            **acoustics,
        },
        "experiment": {"science_model_version": "v2", "support": {"spacing_m": 150.0}},
    }
    cfg = RunConfig.model_validate(_deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base))
    validate_config(cfg)
    return cfg


def run(cfg: RunConfig, platform: str = "static"):
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    return run_survey_v2(cfg, sm, platform, truth=build_latent_truth(cfg, sm))


def test_the_default_is_the_legacy_midpoint_model() -> None:
    """Existing manifests must not silently switch propagation formulation."""
    cfg = RunConfig.model_validate(_load_yaml_mapping(DEFAULT_CONFIG_PATH))
    assert cfg.acoustics.vegetation_path_model == "midpoint_canopy_attenuation"


@pytest.mark.parametrize("platform", ("static", "uav", "ugv"))
def test_both_formulations_run_end_to_end(platform: str) -> None:
    for model in ("midpoint_canopy_attenuation", "path_integrated_vegetation"):
        result = run(make_config(model), platform)
        assert result.n_calls > 0


def test_the_two_formulations_give_different_detections() -> None:
    """A structural change must actually change the observation, or it is not one."""
    midpoint = run(make_config("midpoint_canopy_attenuation"))
    integrated = run(make_config("path_integrated_vegetation"))
    assert midpoint.n_calls == integrated.n_calls  # same shared truth
    assert midpoint.n_detections != integrated.n_detections


def test_the_path_model_is_deterministic() -> None:
    first = run(make_config("path_integrated_vegetation"))
    second = run(make_config("path_integrated_vegetation"))
    assert first.n_detections == second.n_detections


def test_sampling_resolution_changes_only_the_path_model() -> None:
    """Spacing is a knob of the new model and must not perturb the old one."""
    coarse = run(make_config("midpoint_canopy_attenuation", path_sample_spacing_m=100.0))
    fine = run(make_config("midpoint_canopy_attenuation", path_sample_spacing_m=5.0))
    assert coarse.n_detections == fine.n_detections

    coarse_path = run(make_config("path_integrated_vegetation", path_sample_spacing_m=200.0))
    fine_path = run(make_config("path_integrated_vegetation", path_sample_spacing_m=5.0))
    assert coarse_path.n_detections != fine_path.n_detections


def test_zero_vegetation_coefficient_makes_the_models_identical() -> None:
    """With no vegetation term there is nothing for the path model to change."""
    midpoint = run(make_config("midpoint_canopy_attenuation", veg_attenuation_db_per_m=0.0))
    integrated = run(make_config("path_integrated_vegetation", veg_attenuation_db_per_m=0.0))
    assert midpoint.n_detections == integrated.n_detections

"""End-to-end tests for the corrected survey pipeline (`science_model_version: v2`).

Together with `tests/integration/test_paired_truth.py` these close Gate 1 and
Gate 2 at the pipeline level rather than the unit level: three platforms, one
shared truth, one multi-receiver matcher.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.adapters import get_adapter
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey_v2 import run_survey_v2
from forest_acoustics.simulation.truth import build_latent_truth

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}


def make_config(**overrides: dict) -> RunConfig:
    base = {
        "simulation": {"duration_s": 86400, "replications": 1, "master_seed": 20260803},
        "environment": {"width_m": 600, "height_m": 600, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            name: {"enabled": True, "config": path}
            for name, path in PLATFORM_CONFIGS.items()
        },
        "experiment": {
            "science_model_version": "v2",
            "support": {"spacing_m": 150.0},
        },
    }
    merged = _deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    merged = _deep_merge(merged, overrides)
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


@pytest.fixture(scope="module")
def surveys():
    """All three platforms observing one shared truth."""
    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    return cfg, truth, {
        platform: run_survey_v2(cfg, sm, platform, truth=truth)
        for platform in PLATFORM_CONFIGS
    }


# --------------------------------------------------------------------------
# All three platforms run, on one truth
# --------------------------------------------------------------------------


@pytest.mark.parametrize("platform", sorted(PLATFORM_CONFIGS))
def test_each_platform_completes_a_survey(surveys, platform: str) -> None:
    _cfg, truth, results = surveys
    result = results[platform]

    assert result.platform == platform
    assert result.truth_id == truth.truth_id
    assert result.n_calls == len(truth.calls)
    assert result.n_detections >= 0
    assert result.detection_history.y.ndim == 3


def test_all_platforms_share_one_truth_id(surveys) -> None:
    _cfg, truth, results = surveys
    assert {r.truth_id for r in results.values()} == {truth.truth_id}


def test_all_platforms_see_the_same_number_of_calls(surveys) -> None:
    """The WP0 baseline measured 20 662 / 6 860 / 3 747 here. Now they match."""
    _cfg, _truth, results = surveys
    assert len({r.n_calls for r in results.values()}) == 1


def test_platforms_differ_in_sampling_not_in_truth(surveys) -> None:
    _cfg, _truth, results = surveys
    designs = {p: (len(r.intervals), r.detection_history.y.shape[1]) for p, r in results.items()}
    assert len(set(designs.values())) > 1, "platforms should differ in sampling design"


# --------------------------------------------------------------------------
# Multi-receiver behaviour and history structure
# --------------------------------------------------------------------------


def test_static_history_sites_are_support_cells(surveys) -> None:
    _cfg, truth, results = surveys
    history = results["static"].detection_history
    assert np.all(history.site_id >= 0)
    assert np.all(history.site_id < truth.n_support_sites)
    assert np.array_equal(history.z_true, truth.z_true[:, history.site_id])


def test_a_call_can_reach_more_than_one_receiver(surveys) -> None:
    _cfg, _truth, results = surveys
    overlaps = {
        p: r.source_recall["mean_receivers_per_detected_call"] for p, r in results.items()
    }
    assert any(v > 1.0 for v in overlaps.values()), overlaps


def test_source_recall_is_bounded(surveys) -> None:
    _cfg, _truth, results = surveys
    for platform, result in results.items():
        for key in ("call_recall", "source_recall", "species_recall"):
            assert 0.0 <= result.source_recall[key] <= 1.0, (platform, key)


def test_stratum_counts_sum_to_detections(surveys) -> None:
    _cfg, _truth, results = surveys
    for platform, result in results.items():
        assert int(result.stratum_detection_counts.sum()) == result.n_detections, platform


def test_no_interval_extends_beyond_the_survey_window(surveys) -> None:
    """Gate 4 precondition, now enforced for every platform."""
    cfg, _truth, results = surveys
    for platform, result in results.items():
        if len(result.intervals):
            assert np.all(
                result.intervals.active_end_s <= cfg.simulation.duration_s
            ), platform


# --------------------------------------------------------------------------
# Determinism and matcher equivalence
# --------------------------------------------------------------------------


@pytest.mark.parametrize("platform", sorted(PLATFORM_CONFIGS))
def test_surveys_are_reproducible(platform: str) -> None:
    cfg = make_config()

    def run():
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        return run_survey_v2(cfg, sm, platform, truth=build_latent_truth(cfg, sm))

    a, b = run(), run()
    assert a.n_detections == b.n_detections
    assert np.array_equal(a.detection_history.y, b.detection_history.y)


@pytest.mark.parametrize("platform", sorted(PLATFORM_CONFIGS))
def test_reference_and_indexed_matchers_agree_end_to_end(platform: str) -> None:
    """Gate 2, at pipeline level."""
    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)

    fast = run_survey_v2(cfg, sm, platform, truth=truth)
    slow = run_survey_v2(cfg, sm, platform, truth=truth, use_reference_matcher=True)

    assert fast.n_detections == slow.n_detections
    assert np.array_equal(fast.detection_history.y, slow.detection_history.y)
    assert np.array_equal(fast.table.p_detect, slow.table.p_detect)


def test_replications_differ(surveys) -> None:
    cfg = make_config()
    outcomes = []
    for rep in (0, 1):
        sm = SeedManager(cfg.simulation.master_seed).replication(rep)
        outcomes.append(run_survey_v2(cfg, sm, "static", truth=build_latent_truth(cfg, sm)))
    assert outcomes[0].truth_id != outcomes[1].truth_id


# --------------------------------------------------------------------------
# Disturbance wiring
# --------------------------------------------------------------------------


def test_disabling_behavioral_suppression_leaves_calls_untouched() -> None:
    cfg = make_config(
        disturbance={"enabled": True, "behavioral_suppression": False, "masking": True}
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    result = run_survey_v2(cfg, sm, "uav", truth=truth)
    assert result.operational["suppressed_call_fraction"] == 0.0
    assert result.operational["n_calls_observed"] == float(len(truth.calls))


def test_suppression_removes_calls_without_mutating_the_truth() -> None:
    cfg = make_config(
        disturbance={
            "enabled": True,
            "behavioral_suppression": True,
            "masking": True,
            "suppression_amplitude": 0.8,
            "radius_m": 300.0,
            "vertical_scale_m": 100.0,
        }
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    before = truth.calls.t_s.copy()

    result = run_survey_v2(cfg, sm, "uav", truth=truth)

    assert result.operational["suppressed_call_fraction"] > 0.0
    assert np.array_equal(truth.calls.t_s, before)


def test_disabling_masking_silences_platform_noise() -> None:
    cfg = make_config(
        disturbance={"enabled": True, "behavioral_suppression": False, "masking": False}
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_survey_v2(cfg, sm, "uav", truth=build_latent_truth(cfg, sm))
    assert np.all(result.intervals.platform_noise_db == float("-inf"))


# --------------------------------------------------------------------------
# Infeasibility is explicit
# --------------------------------------------------------------------------


def test_an_undeployable_ugv_reports_a_reason_rather_than_crashing() -> None:
    cfg = make_config(
        environment={
            "traversability_params": {
                "intercept": -6.0,
                "passable_threshold": 0.99,
                "obstacle_density": 0.95,
            }
        }
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_survey_v2(cfg, sm, "ugv", truth=build_latent_truth(cfg, sm))

    if len(result.intervals) == 0:
        assert result.infeasible_reason is not None
        assert result.n_detections == 0


def test_ugv_reaches_its_candidates_in_traversable_terrain() -> None:
    """Guards against a silently-crippled UGV adapter.

    The complement of the infeasibility test above: when the ground *is*
    traversable the UGV must actually reach its targets, so a zero-detection
    UGV can only ever mean genuinely hostile terrain.
    """
    cfg = make_config(
        environment={
            "traversability_params": {
                "intercept": 3.0,
                "passable_threshold": 0.4,
                "obstacle_density": 0.05,
            }
        }
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_survey_v2(cfg, sm, "ugv", truth=build_latent_truth(cfg, sm))

    assert result.infeasible_reason is None
    assert result.operational["waypoints_visited"] > 0
    assert result.n_detections > 0


def test_unknown_platform_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown platform"):
        get_adapter("hovercraft")

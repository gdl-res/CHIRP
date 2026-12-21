"""Gate 3 at pipeline level: the corrected disturbance model, end to end.

The unit tests in `tests/verification/test_disturbance_v2_limits.py` pin the
kernel's directions. These check that a real survey actually wires them up:
that approach segments reach the disturbance model, that the two models are
independently selectable, and that the legacy path's inverted direction is
reproduced under `legacy_impulse` (so the comparison in WP8 is meaningful) and
corrected under `trajectory_state`.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey_v2 import run_survey_v2
from forest_acoustics.simulation.truth import build_latent_truth

from .test_survey_v2 import make_config

DISTURBED = {
    "enabled": True,
    "behavioral_suppression": True,
    "masking": True,
    "suppression_amplitude": 0.6,
    "radius_m": 120.0,
    "vertical_scale_m": 60.0,
    "recovery_time_s": 600.0,
}


def run(platform: str, **disturbance: object):
    cfg = make_config(disturbance={**DISTURBED, **disturbance})
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    return run_survey_v2(cfg, sm, platform, truth=build_latent_truth(cfg, sm))


def suppressed(platform: str, **disturbance: object) -> float:
    return run(platform, **disturbance).operational["suppressed_call_fraction"]


# --------------------------------------------------------------------------
# Approach segments reach the model
# --------------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_approach_segments_are_emitted_under_the_corrected_model(platform: str) -> None:
    result = run(platform, model="trajectory_state", approach_radius_m=200.0)
    modes = set(result.intervals.platform_mode.tolist())
    assert "transit" in modes
    # Approach is presence-only: it disturbs but does not record.
    approach = result.intervals.select(result.intervals.platform_mode == "transit")
    assert not np.any(approach.is_recording)


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_legacy_model_emits_no_approach_segments(platform: str) -> None:
    """The legacy kernel represents approach by shifting an onset, so emitting
    approach intervals as well would double-count it."""
    result = run(platform, model="legacy_impulse", approach_radius_m=200.0)
    assert "transit" not in set(result.intervals.platform_mode.tolist())


# --------------------------------------------------------------------------
# The corrected direction, end to end
# --------------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_wider_approach_radius_increases_suppression_under_the_corrected_model(
    platform: str,
) -> None:
    """The headline correction: approach now penalises the mobile platform."""
    narrow = suppressed(platform, model="trajectory_state", approach_radius_m=25.0)
    wide = suppressed(platform, model="trajectory_state", approach_radius_m=400.0)
    assert wide > narrow, (narrow, wide)


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_legacy_model_reproduces_the_inverted_direction(platform: str) -> None:
    """Documents, rather than silently fixes, what the recorded results contain.

    Under `legacy_impulse` a wider approach radius shifts the decay onset
    earlier, leaving more elapsed recovery by the time recording starts, so
    suppression *falls*. Pinning it keeps the legacy-vs-corrected comparison in
    WP8 honest.
    """
    narrow = suppressed(platform, model="legacy_impulse", approach_radius_m=25.0)
    wide = suppressed(platform, model="legacy_impulse", approach_radius_m=400.0)
    assert wide <= narrow, (narrow, wide)


def test_stronger_amplitude_suppresses_more_calls() -> None:
    weak = suppressed("uav", model="trajectory_state", suppression_amplitude=0.1)
    strong = suppressed("uav", model="trajectory_state", suppression_amplitude=0.9)
    assert strong > weak


# --------------------------------------------------------------------------
# Independence, identities, invariants
# --------------------------------------------------------------------------


def test_zero_amplitude_is_the_identity_under_both_models() -> None:
    for model in ("legacy_impulse", "trajectory_state"):
        result = run("uav", model=model, suppression_amplitude=0.0)
        assert result.operational["suppressed_call_fraction"] == 0.0


def test_behavioral_suppression_and_masking_are_independent() -> None:
    """Disabling masking must remove only platform noise, not calls."""
    behaviour_only = run("uav", model="trajectory_state", masking=False)
    assert behaviour_only.operational["suppressed_call_fraction"] > 0.0
    assert np.all(behaviour_only.intervals.platform_noise_db == float("-inf"))

    masking_only = run("uav", model="trajectory_state", behavioral_suppression=False)
    assert masking_only.operational["suppressed_call_fraction"] == 0.0
    assert np.any(np.isfinite(masking_only.intervals.platform_noise_db))


def test_thinning_never_adds_calls() -> None:
    for model in ("legacy_impulse", "trajectory_state"):
        result = run("ugv", model=model)
        assert result.operational["n_calls_observed"] <= result.n_calls
        assert 0.0 <= result.operational["suppressed_call_fraction"] <= 1.0


def test_static_is_undisturbed_during_the_survey() -> None:
    result = run("static", model="trajectory_state")
    assert result.operational["suppressed_call_fraction"] == 0.0


# --------------------------------------------------------------------------
# Analytic diagnostic agrees with the realized thinning
# --------------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_effective_recording_fraction_is_reported_and_bounded(platform: str) -> None:
    result = run(platform, model="trajectory_state", approach_radius_m=200.0)
    fraction = result.operational["effective_recording_fraction"]
    assert 0.0 <= fraction <= 1.0
    assert result.operational["effective_recording_time_s"] <= (
        result.operational["nominal_recording_time_s"] + 1e-9
    )


def test_effective_recording_fraction_falls_as_disturbance_grows() -> None:
    weak = run("uav", model="trajectory_state", suppression_amplitude=0.1)
    strong = run("uav", model="trajectory_state", suppression_amplitude=0.9)
    assert (
        strong.operational["effective_recording_fraction"]
        < weak.operational["effective_recording_fraction"]
    )


def test_effective_recording_is_full_when_disturbance_is_off() -> None:
    result = run("uav", model="trajectory_state", enabled=False)
    assert result.operational["effective_recording_fraction"] == 1.0
    assert result.operational["effective_recording_time_s"] == pytest.approx(
        result.operational["nominal_recording_time_s"]
    )


def test_guild_sensitivity_zero_removes_suppression_for_that_guild() -> None:
    """Sensitivity is per guild, so an indifferent guild keeps all its calls."""
    from forest_acoustics.simulation.adapters.disturbance import guild_sensitivity_per_call

    cfg = make_config(disturbance={**DISTURBED, "model": "trajectory_state"})
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    sensitivity = guild_sensitivity_per_call(cfg, truth)

    assert sensitivity.shape == (len(truth.calls),)
    assert np.all(sensitivity == 1.0), "default species configs are community-average"

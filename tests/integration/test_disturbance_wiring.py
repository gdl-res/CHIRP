"""Integration tests for the Milestone-6 disturbance/masking wiring.

Exercises the three changes made to
:mod:`forest_acoustics.simulation.uav_survey` and
:mod:`forest_acoustics.simulation.ugv_survey` for CLAUDE.md's Milestone-6
acceptance criterion ("disturbance and masking can be toggled
independently"):

1. acoustic masking (platform self-noise passed to
   :func:`~forest_acoustics.acoustics.observe_calls`) is now independently
   gated on ``cfg.disturbance.masking``, separate from behavioral
   suppression (``cfg.disturbance.behavioral_suppression``, already gated
   inside :func:`~forest_acoustics.disturbance.apply_suppression`);
2. behavioral-disturbance onset now accounts for approach transit (entering
   the approach radius before reaching the recording waypoint), not only
   the arrival instant;
3. six new disturbance-diagnostic keys
   (``nominal_recording_time_s``, ``effective_recording_time_s``,
   ``effective_recording_fraction``, ``suppressed_call_fraction``,
   ``masking_enabled``, ``behavioral_suppression_enabled``) are recorded in
   ``UAVSurveyResult.operational`` / ``UGVSurveyResult.operational`` and
   flow through to ``replication_metrics.parquet`` via
   :mod:`forest_acoustics.simulation.engine`.

Uses ``configs/experiments/m3_uav.yaml`` / ``configs/experiments/m4_ugv.yaml``
plus ``model_copy`` overrides, matching the existing
``tests/integration/test_uav_survey.py`` / ``test_ugv_survey.py`` idiom.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import yaml

from forest_acoustics.config import RunConfig, UGVCfg, load_config
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import run_simulation
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.uav_survey import run_uav_survey
from forest_acoustics.simulation.ugv_survey import run_ugv_survey

M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"


def _with_disturbance(cfg: RunConfig, **overrides: object) -> RunConfig:
    return cfg.model_copy(update={"disturbance": cfg.disturbance.model_copy(update=overrides)})


def _write_ugv_cfg(cfg: UGVCfg, tmp_path: Path, tag: str) -> Path:
    path = tmp_path / f"ugv_{tag}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.model_dump(mode="json"), f)
    return path


def _with_ugv_config_path(cfg: RunConfig, config_path: Path) -> RunConfig:
    return cfg.model_copy(
        update={
            "platforms": cfg.platforms.model_copy(
                update={
                    "ugv": cfg.platforms.ugv.model_copy(update={"config": str(config_path)}),
                }
            )
        }
    )


# ---------------------------------------------------------------------------
# Independent masking / behavioral-suppression toggles -- UAV
# ---------------------------------------------------------------------------


def test_uav_masking_and_suppression_toggle_independently() -> None:
    cfg = load_config(M3_CONFIG_PATH)

    results = {}
    for masking, suppression in itertools.product([True, False], repeat=2):
        variant_cfg = _with_disturbance(cfg, masking=masking, behavioral_suppression=suppression)
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        results[(masking, suppression)] = run_uav_survey(variant_cfg, sm)

    for (masking, suppression), result in results.items():
        assert result.operational["masking_enabled"] == (1.0 if masking else 0.0)
        assert result.operational["behavioral_suppression_enabled"] == (1.0 if suppression else 0.0)

    # Suppression off (either masking state) must yield
    # suppressed_call_fraction == 0 (nothing thinned, i.e. 100% of in-window
    # calls retained), which -- since the in-window call population itself
    # (`n_calls_before_suppression`) is identical between the suppression
    # on/off variants (it depends only on the call-generation and
    # site/window model, not on the disturbance config) -- means at least as
    # many calls are retained as under suppression-on's `>= 0` suppressed
    # fraction. Detections themselves are not compared directly here: the
    # "sensor" RNG stream draw *count* also depends on how many calls survive
    # suppression at each site, so its per-draw alignment (and hence the
    # exact detection outcomes) can shift between the two branches even
    # though the underlying physical model can only ever thin, never add,
    # calls.
    for masking in (True, False):
        no_suppression = results[(masking, False)]
        with_suppression = results[(masking, True)]
        assert no_suppression.operational["suppressed_call_fraction"] == 0.0
        assert with_suppression.operational["suppressed_call_fraction"] >= 0.0
        assert no_suppression.n_calls == with_suppression.n_calls

    # Masking off must yield a quieter noise floor than masking on, holding
    # suppression fixed: detections with masking off must be >= detections
    # with masking on (masking can only reduce detections, never add them).
    for suppression in (True, False):
        masking_off = results[(False, suppression)]
        masking_on = results[(True, suppression)]
        assert masking_off.n_detections >= masking_on.n_detections

    # All four runs must be mutually distinguishable via the recorded
    # diagnostics (no two configurations silently collapse to the same
    # toggle state).
    toggle_states = {
        (r.operational["masking_enabled"], r.operational["behavioral_suppression_enabled"])
        for r in results.values()
    }
    assert len(toggle_states) == 4


# ---------------------------------------------------------------------------
# Independent masking / behavioral-suppression toggles -- UGV
# ---------------------------------------------------------------------------


def test_ugv_masking_and_suppression_toggle_independently() -> None:
    cfg = load_config(M4_CONFIG_PATH)

    results = {}
    for masking, suppression in itertools.product([True, False], repeat=2):
        variant_cfg = _with_disturbance(cfg, masking=masking, behavioral_suppression=suppression)
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        results[(masking, suppression)] = run_ugv_survey(variant_cfg, sm)

    for (masking, suppression), result in results.items():
        assert result.operational["masking_enabled"] == (1.0 if masking else 0.0)
        assert result.operational["behavioral_suppression_enabled"] == (1.0 if suppression else 0.0)

    for masking in (True, False):
        no_suppression = results[(masking, False)]
        assert no_suppression.operational["suppressed_call_fraction"] == 0.0

    for suppression in (True, False):
        masking_off = results[(False, suppression)]
        masking_on = results[(True, suppression)]
        assert masking_off.n_detections >= masking_on.n_detections

    toggle_states = {
        (r.operational["masking_enabled"], r.operational["behavioral_suppression_enabled"])
        for r in results.values()
    }
    assert len(toggle_states) == 4


# ---------------------------------------------------------------------------
# Effective recording time / fraction
# ---------------------------------------------------------------------------


def test_uav_effective_recording_fraction_bounds() -> None:
    cfg = load_config(M3_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    on_result = run_uav_survey(cfg, sm)  # m3_uav.yaml: suppression on, amplitude 0.6

    fraction = on_result.operational["effective_recording_fraction"]
    assert 0.0 < fraction <= 1.0

    zero_amplitude_cfg = _with_disturbance(cfg, suppression_amplitude=0.0)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    zero_result = run_uav_survey(zero_amplitude_cfg, sm)
    assert zero_result.operational["effective_recording_fraction"] == 1.0

    suppression_off_cfg = _with_disturbance(cfg, behavioral_suppression=False)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    off_result = run_uav_survey(suppression_off_cfg, sm)
    assert off_result.operational["effective_recording_fraction"] == 1.0


def test_ugv_effective_recording_fraction_bounds_and_settling_effect(tmp_path: Path) -> None:
    cfg = load_config(M4_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    on_result = run_ugv_survey(cfg, sm)  # m4_ugv.yaml: suppression on, amplitude 0.6

    fraction = on_result.operational["effective_recording_fraction"]
    assert 0.0 < fraction <= 1.0

    zero_amplitude_cfg = _with_disturbance(cfg, suppression_amplitude=0.0)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    zero_result = run_ugv_survey(zero_amplitude_cfg, sm)
    assert zero_result.operational["effective_recording_fraction"] == 1.0

    # Larger settling time gives more recovery head start before the
    # recording window opens, so the effective-recording fraction should be
    # at least as large as the baseline (smaller) settling time.
    assert cfg.platforms.ugv.config is not None
    base_ugv_cfg = UGVCfg.from_yaml(cfg.platforms.ugv.config)
    big_settling_cfg = base_ugv_cfg.model_copy(update={"settling_time_s": 240.0})
    big_settling_path = _write_ugv_cfg(big_settling_cfg, tmp_path, "big_settling")
    cfg_big_settling = _with_ugv_config_path(cfg, big_settling_path)

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    big_settling_result = run_ugv_survey(cfg_big_settling, sm)

    assert (
        big_settling_result.operational["effective_recording_fraction"]
        >= on_result.operational["effective_recording_fraction"]
    )


# ---------------------------------------------------------------------------
# Approach disturbance
# ---------------------------------------------------------------------------


# NOTE (open modeling question, flagged for the Priority-2 disturbance study):
# the disturbance model is `p = amplitude * exposure *
# exp(-(t_s - onset) / recovery)`, i.e. suppression PEAKS at the onset and
# recovers exponentially thereafter. A larger approach radius shifts the onset
# EARLIER, so by the time the recording window opens MORE recovery has elapsed
# and the realized suppression is <= the no-approach case (verified at both
# K=1 and K=many below). This is coherent ("a platform detected from farther
# away gives animals a longer head start to recover") but it is the OPPOSITE of
# the design intent that approach disturbance should PENALISE mobile platforms.
# These tests assert the model's actual, verified behaviour; whether the model
# should instead sustain suppression throughout the platform's presence is a
# Priority-2 decision, not silently resolved here.


def test_uav_approach_radius_does_not_increase_suppression() -> None:
    cfg = load_config(M3_CONFIG_PATH)
    no_approach_cfg = _with_disturbance(cfg, approach_radius_m=None)
    large_approach_cfg = _with_disturbance(cfg, approach_radius_m=300.0)

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    no_approach_result = run_uav_survey(no_approach_cfg, sm)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    large_approach_result = run_uav_survey(large_approach_cfg, sm)

    # Both runs must complete and record a valid diagnostic in [0, 1].
    for result in (no_approach_result, large_approach_result):
        assert 0.0 <= result.operational["suppressed_call_fraction"] <= 1.0

    # Earlier onset (larger approach radius) => more recovery elapsed by
    # recording time => suppression no greater than the no-approach case.
    assert (
        large_approach_result.operational["suppressed_call_fraction"]
        <= no_approach_result.operational["suppressed_call_fraction"]
    )


def test_ugv_approach_radius_does_not_increase_suppression() -> None:
    cfg = load_config(M4_CONFIG_PATH)
    no_approach_cfg = _with_disturbance(cfg, approach_radius_m=None)
    large_approach_cfg = _with_disturbance(cfg, approach_radius_m=300.0)

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    no_approach_result = run_ugv_survey(no_approach_cfg, sm)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    large_approach_result = run_ugv_survey(large_approach_cfg, sm)

    for result in (no_approach_result, large_approach_result):
        assert 0.0 <= result.operational["suppressed_call_fraction"] <= 1.0

    assert (
        large_approach_result.operational["suppressed_call_fraction"]
        <= no_approach_result.operational["suppressed_call_fraction"]
    )


def test_approach_offset_disabled_when_behavioral_suppression_off() -> None:
    """When behavioral suppression is off, the approach-radius offset must
    not be applied (there is nothing to offset): a large approach radius
    must not change the (zero) suppressed-call fraction.
    """
    cfg = load_config(M3_CONFIG_PATH)
    suppression_off_cfg = _with_disturbance(cfg, behavioral_suppression=False)
    large_approach_cfg = _with_disturbance(
        cfg, behavioral_suppression=False, approach_radius_m=300.0
    )

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result_a = run_uav_survey(suppression_off_cfg, sm)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result_b = run_uav_survey(large_approach_cfg, sm)

    assert result_a.operational["suppressed_call_fraction"] == 0.0
    assert result_b.operational["suppressed_call_fraction"] == 0.0
    assert result_a.n_detections == result_b.n_detections


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_uav_disturbance_diagnostics_deterministic() -> None:
    cfg = load_config(M3_CONFIG_PATH)

    result_a = run_uav_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_uav_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    diagnostic_keys = (
        "nominal_recording_time_s",
        "effective_recording_time_s",
        "effective_recording_fraction",
        "suppressed_call_fraction",
        "masking_enabled",
        "behavioral_suppression_enabled",
    )
    for key in diagnostic_keys:
        assert result_a.operational[key] == result_b.operational[key]


def test_ugv_disturbance_diagnostics_deterministic() -> None:
    cfg = load_config(M4_CONFIG_PATH)

    result_a = run_ugv_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_ugv_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    diagnostic_keys = (
        "nominal_recording_time_s",
        "effective_recording_time_s",
        "effective_recording_fraction",
        "suppressed_call_fraction",
        "masking_enabled",
        "behavioral_suppression_enabled",
    )
    for key in diagnostic_keys:
        assert result_a.operational[key] == result_b.operational[key]


# ---------------------------------------------------------------------------
# Regression: run_simulation still works, new columns present
# ---------------------------------------------------------------------------


def test_run_simulation_m3_uav_has_new_diagnostic_columns(tmp_path: Path) -> None:
    cfg = load_config(M3_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")
    for col in (
        "nominal_recording_time_s",
        "effective_recording_time_s",
        "effective_recording_fraction",
        "suppressed_call_fraction",
        "masking_enabled",
        "behavioral_suppression_enabled",
    ):
        assert col in frame.columns, f"missing disturbance-diagnostic column {col}"
    assert len(frame) == cfg.simulation.replications
    assert set(frame["platform"].unique()) == {"uav"}
    assert set(frame["status"].unique()) == {"completed"}


def test_run_simulation_m4_ugv_has_new_diagnostic_columns(tmp_path: Path) -> None:
    cfg = load_config(M4_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")
    for col in (
        "nominal_recording_time_s",
        "effective_recording_time_s",
        "effective_recording_fraction",
        "suppressed_call_fraction",
        "masking_enabled",
        "behavioral_suppression_enabled",
    ):
        assert col in frame.columns, f"missing disturbance-diagnostic column {col}"
    assert len(frame) == cfg.simulation.replications
    assert set(frame["platform"].unique()) == {"ugv"}
    assert set(frame["status"].unique()) == {"completed"}

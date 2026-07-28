"""Verification tests: Milestone-6 disturbance-STUDY limiting-case invariants
(math-model doc §7/§13; CLAUDE.md "Disturbance implementation" verification
bullets and "Milestone 6: disturbance study" acceptance criteria).

This module targets the Milestone-6-specific analytics layered on top of the
Milestone-3 behavioral-disturbance primitives already covered by
``tests/verification/test_disturbance_limits.py``: effective recording time
under settling/recovery (§13), minimum settling time, repeated-exposure
cumulative suppression and habituation (§7.6), and the "disturbance and
masking can be toggled independently" / "interpretable recovery curves"
acceptance criteria for the disturbance study as a whole.

Specifically, verbatim from the task brief, this file establishes:

- ``effective_recording_time_s`` matches the closed form (§13, eq. 103) on
  hand-computed cases, with the fraction always in ``[0, 1]``;
- ``effective_recording_fraction`` -> 1 in the recovered limits (large
  settling, zero amplitude, instantaneous recovery);
- ``recovery_curve`` / ``recovery_multiplier`` approach baseline as elapsed
  time grows, equal ``1 - A`` at elapsed 0, and are strictly increasing in
  elapsed time for ``A > 0``, ``tau > 0``;
- ``min_settling_time_s`` is monotone in the target fraction and in the
  amplitude, and is exactly ``0`` when the target is already met at ``W=0``;
- masking and behavioral suppression toggle independently across all four
  combinations, at both the config-flag level and the study-level
  ``operational`` diagnostics, for a UGV survey;
- a longer UGV settling time (an interpretable "recovery curve" effect)
  yields a higher effective-recording fraction and a lower suppressed-call
  fraction -- the Milestone-6 "interpretable recovery curves" acceptance
  criterion;
- repeated/overlapping exposures never produce an invalid (negative or >1)
  suppression total, and habituation strictly attenuates amplitude with
  exposure count;
- ``apply_suppression`` is an exact no-op at the study level when disturbance
  is effectively zero, guarding the "zero disturbance leaves calling
  unchanged" invariant above the raw-function unit-test layer.

Import order note: imports ``forest_acoustics.config`` before
``forest_acoustics.disturbance``/``forest_acoustics.simulation``, matching
every other file in this directory's practice (see
``tests/verification/test_occupancy_recovery.py``'s module docstring).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import yaml

from forest_acoustics.config import DisturbanceCfg, RunConfig, UGVCfg, load_config
from forest_acoustics.disturbance import (
    apply_suppression,
    cumulative_suppression,
    effective_recording_fraction,
    effective_recording_time_s,
    habituated_amplitude,
    min_settling_time_s,
    recovery_curve,
    recovery_multiplier,
)
from forest_acoustics.metrics.disturbance import analytic_recovery_curve, min_settling_report
from forest_acoustics.simulation.records import CallSet
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.ugv_survey import run_ugv_survey

M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"
SPECIES_IDS = ["test_species"]


def _with_disturbance(cfg: RunConfig, **overrides: object) -> RunConfig:
    return cfg.model_copy(update={"disturbance": cfg.disturbance.model_copy(update=overrides)})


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


def _write_ugv_cfg(cfg: UGVCfg, tmp_path: Path, tag: str) -> Path:
    path = tmp_path / f"ugv_{tag}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.model_dump(mode="json"), f)
    return path


def _make_calls(
    n: int,
    x_m: np.ndarray | float,
    t_s: np.ndarray | float,
    z_m: np.ndarray | float = 5.0,
) -> CallSet:
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.broadcast_to(np.asarray(t_s, dtype=np.float64), (n,)).copy(),
        x_m=np.broadcast_to(np.asarray(x_m, dtype=np.float64), (n,)).copy(),
        y_m=np.zeros(n),
        z_m=np.broadcast_to(np.asarray(z_m, dtype=np.float64), (n,)).copy(),
        level_db=np.full(n, 80.0),
        center_frequency_hz=np.full(n, 2000.0),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 1.0),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# "Effective recording matches analytic" closed form (§13, eq. 103).
# ---------------------------------------------------------------------------


def _closed_form_t_eff(t_rec: float, w: float, amplitude: float, tau: float) -> float:
    return t_rec - amplitude * tau * (np.exp(-w / tau) - np.exp(-(w + t_rec) / tau))


@pytest.mark.parametrize(
    "t_rec,w,amplitude,tau",
    [
        (60.0, 0.0, 0.6, 300.0),
        (60.0, 120.0, 0.6, 300.0),
        (300.0, 0.0, 0.9, 60.0),
        (300.0, 600.0, 0.9, 60.0),
        (120.0, 30.0, 0.3, 45.0),
        (3600.0, 0.0, 0.5, 3600.0),
    ],
)
def test_effective_recording_time_matches_hand_computed_closed_form(
    t_rec: float, w: float, amplitude: float, tau: float
) -> None:
    expected = _closed_form_t_eff(t_rec, w, amplitude, tau)
    got = effective_recording_time_s(
        recording_time_s=t_rec, settling_time_s=w, amplitude=amplitude, recovery_time_s=tau
    )
    assert got == pytest.approx(expected, rel=1e-9)
    assert 0.0 <= got <= t_rec

    fraction = effective_recording_fraction(
        recording_time_s=t_rec, settling_time_s=w, amplitude=amplitude, recovery_time_s=tau
    )
    assert fraction == pytest.approx(expected / t_rec, rel=1e-9)
    assert 0.0 <= fraction <= 1.0


# ---------------------------------------------------------------------------
# "Effective fraction -> 1 in the recovered limits."
# ---------------------------------------------------------------------------


def test_effective_fraction_approaches_one_as_settling_grows() -> None:
    fraction = effective_recording_fraction(
        recording_time_s=60.0, settling_time_s=1.0e7, amplitude=0.9, recovery_time_s=300.0
    )
    assert fraction == pytest.approx(1.0, abs=1e-9)


def test_effective_fraction_is_one_when_amplitude_zero() -> None:
    fraction = effective_recording_fraction(
        recording_time_s=60.0, settling_time_s=0.0, amplitude=0.0, recovery_time_s=300.0
    )
    assert fraction == pytest.approx(1.0)


def test_effective_fraction_is_one_when_recovery_instantaneous() -> None:
    fraction = effective_recording_fraction(
        recording_time_s=60.0, settling_time_s=0.0, amplitude=0.9, recovery_time_s=0.0
    )
    assert fraction == pytest.approx(1.0)


def test_effective_fraction_monotonically_nondecreasing_in_settling_time() -> None:
    settling_times = np.geomspace(1e-3, 1e6, 25)
    fractions = np.array(
        [
            effective_recording_fraction(
                recording_time_s=60.0,
                settling_time_s=float(w),
                amplitude=0.8,
                recovery_time_s=300.0,
            )
            for w in settling_times
        ]
    )
    assert np.all(np.diff(fractions) >= -1e-12)


# ---------------------------------------------------------------------------
# "Recovery approaches baseline" / interpretable recovery curve.
# ---------------------------------------------------------------------------


def test_recovery_curve_equals_one_minus_amplitude_at_zero_elapsed() -> None:
    curve = recovery_curve(amplitude=0.7, recovery_time_s=200.0, elapsed_times_s=np.array([0.0]))
    assert curve[0] == pytest.approx(0.3)


def test_recovery_curve_approaches_baseline_as_elapsed_grows() -> None:
    curve = recovery_curve(amplitude=0.7, recovery_time_s=200.0, elapsed_times_s=np.array([1.0e8]))
    assert curve[0] == pytest.approx(1.0, abs=1e-9)


def test_recovery_curve_strictly_increasing_for_positive_amplitude_and_tau() -> None:
    elapsed = np.linspace(0.0, 5000.0, 200)
    curve = recovery_curve(amplitude=0.5, recovery_time_s=300.0, elapsed_times_s=elapsed)
    assert np.all(np.diff(curve) > 0.0)


def test_recovery_multiplier_matches_recovery_curve() -> None:
    elapsed = np.linspace(0.0, 1000.0, 50)
    a, tau = 0.4, 250.0
    np.testing.assert_allclose(
        recovery_curve(a, tau, elapsed), recovery_multiplier(elapsed, a, tau)
    )


def test_analytic_recovery_curve_table_matches_raw_recovery_curve() -> None:
    settling_times = np.array([0.0, 50.0, 300.0, 3000.0])
    table = analytic_recovery_curve(
        amplitude=0.6, recovery_time_s=300.0, settling_times_s=settling_times
    )
    np.testing.assert_allclose(
        table["recovered_fraction"].to_numpy(),
        recovery_curve(0.6, 300.0, settling_times),
    )
    assert np.all(np.diff(table["recovered_fraction"].to_numpy()) >= 0.0)


# ---------------------------------------------------------------------------
# "Min settling monotone."
# ---------------------------------------------------------------------------


def test_min_settling_time_larger_target_needs_at_least_as_much_settling() -> None:
    for amplitude, tau in [(0.6, 300.0), (0.9, 60.0), (0.3, 900.0)]:
        w_80 = min_settling_time_s(0.80, amplitude, tau)
        w_95 = min_settling_time_s(0.95, amplitude, tau)
        assert w_95 >= w_80


def test_min_settling_time_larger_amplitude_needs_at_least_as_much_settling() -> None:
    w_small_a = min_settling_time_s(0.95, 0.3, 300.0)
    w_large_a = min_settling_time_s(0.95, 0.9, 300.0)
    assert w_large_a >= w_small_a


def test_min_settling_time_zero_when_target_already_met_at_zero_settling() -> None:
    # 1 - target_fraction >= amplitude means the instantaneous recovery
    # already present at W=0 (namely 1 - amplitude) meets the target.
    assert min_settling_time_s(target_fraction=0.5, amplitude=0.3, recovery_time_s=300.0) == 0.0
    assert min_settling_time_s(target_fraction=0.8, amplitude=0.0, recovery_time_s=300.0) == 0.0
    assert min_settling_time_s(target_fraction=0.8, amplitude=0.5, recovery_time_s=0.0) == 0.0


def test_min_settling_time_never_negative() -> None:
    for target in (0.0, 0.5, 0.8, 0.95, 0.99):
        for amplitude in (0.0, 0.3, 0.6, 1.0):
            for tau in (0.0, 60.0, 3000.0):
                assert min_settling_time_s(target, amplitude, tau) >= 0.0


def test_min_settling_report_is_consistent_with_min_settling_time_s() -> None:
    report = min_settling_report(amplitude=0.6, recovery_time_s=300.0, targets=(0.8, 0.95))
    assert report[0.8] == pytest.approx(min_settling_time_s(0.8, 0.6, 300.0))
    assert report[0.95] == pytest.approx(min_settling_time_s(0.95, 0.6, 300.0))
    assert report[0.95] >= report[0.8]


# ---------------------------------------------------------------------------
# "Disturbance and masking toggle INDEPENDENTLY" (UGV study level).
# ---------------------------------------------------------------------------


def test_ugv_masking_and_suppression_toggle_independently_at_study_level() -> None:
    # m4_ugv.yaml's own suppression_amplitude=0.6 / radius_m=40 / tau=300s
    # combination gives such a low per-call suppression probability (most
    # in-window calls arrive long after the platform's approach onset, well
    # past the tau=300s recovery time constant) that a single replication's
    # `suppressed_call_fraction` is legitimately 0 a nontrivial fraction of
    # the time by chance (observed directly: expected ~2 calls suppressed
    # out of ~50 in-window calls at this seed). That is a sampling-variance
    # property of the *default scenario*, not of the toggle-independence
    # invariant under test here, so this test strengthens amplitude and
    # recovery_time_s (and decouples approach_radius_m from the widened
    # exposure radius_m so the approach-onset timing is unaffected) to make
    # suppression overwhelmingly likely whenever behavioral_suppression is
    # on, while leaving the masking/behavioral_suppression toggle semantics
    # themselves untouched.
    cfg = load_config(M4_CONFIG_PATH)
    cfg = _with_disturbance(
        cfg,
        radius_m=2000.0,
        approach_radius_m=40.0,
        suppression_amplitude=0.95,
        recovery_time_s=1.0e6,
    )

    results = {}
    for masking, suppression in itertools.product([True, False], repeat=2):
        variant_cfg = _with_disturbance(cfg, masking=masking, behavioral_suppression=suppression)
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        results[(masking, suppression)] = run_ugv_survey(variant_cfg, sm)

    # Flags recorded verbatim.
    for (masking, suppression), result in results.items():
        assert result.operational["masking_enabled"] == (1.0 if masking else 0.0)
        assert result.operational["behavioral_suppression_enabled"] == (1.0 if suppression else 0.0)

    # suppressed_call_fraction == 0 exactly when behavioral_suppression is
    # off, and > 0 when on (amplitude=0.6 > 0 in m4_ugv.yaml), regardless of
    # the masking state -- the two toggles are independent.
    for masking in (True, False):
        off = results[(masking, False)]
        on = results[(masking, True)]
        assert off.operational["suppressed_call_fraction"] == 0.0
        assert on.operational["suppressed_call_fraction"] > 0.0

    # Masking off must never detect fewer calls than masking on, at fixed
    # suppression state (masking only ever adds noise, never removes it).
    for suppression in (True, False):
        masking_off = results[(False, suppression)]
        masking_on = results[(True, suppression)]
        assert masking_off.n_detections >= masking_on.n_detections

    # All four (masking, suppression) combinations are mutually reachable
    # and distinguishable via the recorded diagnostics.
    toggle_states = {
        (r.operational["masking_enabled"], r.operational["behavioral_suppression_enabled"])
        for r in results.values()
    }
    assert len(toggle_states) == 4


# ---------------------------------------------------------------------------
# "Recovery curve is interpretable (settling helps)" -- Milestone-6
# acceptance criterion.
# ---------------------------------------------------------------------------


def test_ugv_longer_settling_improves_effective_recording_and_reduces_suppression(
    tmp_path: Path,
) -> None:
    cfg = load_config(M4_CONFIG_PATH)  # suppression_amplitude=0.6 > 0, masking+suppression on
    assert cfg.platforms.ugv.config is not None
    base_ugv_cfg = UGVCfg.from_yaml(cfg.platforms.ugv.config)

    short_settling_cfg = base_ugv_cfg.model_copy(update={"settling_time_s": 0.0})
    long_settling_cfg = base_ugv_cfg.model_copy(update={"settling_time_s": 240.0})

    short_path = _write_ugv_cfg(short_settling_cfg, tmp_path, "short")
    long_path = _write_ugv_cfg(long_settling_cfg, tmp_path, "long")

    cfg_short = _with_ugv_config_path(cfg, short_path)
    cfg_long = _with_ugv_config_path(cfg, long_path)

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    short_result = run_ugv_survey(cfg_short, sm)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    long_result = run_ugv_survey(cfg_long, sm)

    assert (
        long_result.operational["effective_recording_fraction"]
        >= short_result.operational["effective_recording_fraction"]
    )
    assert (
        long_result.operational["suppressed_call_fraction"]
        <= short_result.operational["suppressed_call_fraction"]
    )


# ---------------------------------------------------------------------------
# "Repeated exposures never yield invalid rates."
# ---------------------------------------------------------------------------


def test_cumulative_suppression_clamped_to_valid_probability_under_many_strong_passes() -> None:
    n_passes = 50
    exposure_factors = np.full(n_passes, 1.0)  # maximal spatial exposure every pass
    elapsed_times_s = np.zeros(n_passes)  # every pass at peak suppression simultaneously
    total = cumulative_suppression(
        exposure_factors, elapsed_times_s, amplitude=0.9, recovery_time_s=60.0
    )
    assert 0.0 <= total <= 1.0
    retained_fraction = 1.0 - total
    assert retained_fraction >= 0.0


@pytest.mark.parametrize("amplitude", [0.0, 0.3, 0.7, 1.0])
@pytest.mark.parametrize("n_passes", [1, 5, 200])
def test_cumulative_suppression_never_exceeds_one_across_sweep(
    amplitude: float, n_passes: int
) -> None:
    rng = np.random.default_rng(7)
    exposure_factors = rng.uniform(0.0, 1.0, n_passes)
    elapsed_times_s = rng.uniform(0.0, 100.0, n_passes)
    total = cumulative_suppression(exposure_factors, elapsed_times_s, amplitude, 30.0)
    assert 0.0 <= total <= 1.0
    assert np.isfinite(total)


def test_habituated_amplitude_in_bounds_and_decreasing_in_exposures() -> None:
    base_amplitude = 0.8
    habituation_rate = 0.2
    exposures = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 50.0])
    amplitudes = np.array(
        [habituated_amplitude(base_amplitude, n, habituation_rate) for n in exposures]
    )
    assert amplitudes[0] == pytest.approx(base_amplitude)
    assert np.all(amplitudes >= 0.0)
    assert np.all(amplitudes <= base_amplitude)
    assert np.all(np.diff(amplitudes) <= 0.0)


def test_habituated_amplitude_unaffected_when_habituation_disabled() -> None:
    for n in (0.0, 1.0, 10.0):
        assert habituated_amplitude(0.7, n, habituation_rate=0.0) == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# "Zero disturbance no-op" at the study level.
# ---------------------------------------------------------------------------


def _m4_disturbance_cfg(**overrides: float | bool) -> DisturbanceCfg:
    cfg = load_config(M4_CONFIG_PATH).disturbance
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    return cfg


@pytest.mark.parametrize(
    "overrides",
    [
        {"suppression_amplitude": 0.0},
        {"enabled": False},
        {"behavioral_suppression": False},
    ],
    ids=["zero-amplitude", "disturbance-disabled", "behavioral-suppression-disabled"],
)
def test_apply_suppression_is_exact_noop_under_zero_disturbance_conditions(
    overrides: dict[str, float | bool],
) -> None:
    cfg = _m4_disturbance_cfg(**overrides)
    calls = _make_calls(n=200, x_m=np.linspace(0.0, 200.0, 200), t_s=np.linspace(0.0, 1000.0, 200))
    gen = np.random.default_rng(42)

    out = apply_suppression(calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=gen)

    assert len(out) == len(calls)
    np.testing.assert_array_equal(out.t_s, calls.t_s)
    np.testing.assert_array_equal(out.x_m, calls.x_m)
    np.testing.assert_array_equal(out.z_m, calls.z_m)
    np.testing.assert_array_equal(out.source_id, calls.source_id)


def test_ugv_survey_zero_disturbance_reports_full_effective_recording_fraction() -> None:
    cfg = load_config(M4_CONFIG_PATH)
    zero_amplitude_cfg = _with_disturbance(cfg, suppression_amplitude=0.0)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_ugv_survey(zero_amplitude_cfg, sm)

    assert result.operational["effective_recording_fraction"] == 1.0
    assert result.operational["suppressed_call_fraction"] == 0.0

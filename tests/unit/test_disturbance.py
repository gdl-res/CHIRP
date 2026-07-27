"""Unit tests for the Milestone-3 behavioral-disturbance module.

Covers `forest_acoustics.disturbance`: the spatial exposure kernel
(`exposure.py`), the elapsed-time recovery shape (`recovery.py`), and the
call-set thinning suppression mechanism (`suppression.py`), per math-model
doc §7.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.models import DisturbanceCfg
from forest_acoustics.disturbance import (
    apply_suppression,
    exposure_factor,
    horizontal_decay,
    recovery_multiplier,
    suppression_at_elapsed,
    suppression_probability,
    vertical_sensitivity,
)
from forest_acoustics.simulation.records import CallSet

SPECIES_IDS = ["test_species"]


def _make_calls(
    x_m: np.ndarray,
    y_m: np.ndarray,
    z_m: np.ndarray,
    t_s: np.ndarray,
) -> CallSet:
    n = len(t_s)
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.asarray(t_s, dtype=np.float64),
        x_m=np.asarray(x_m, dtype=np.float64),
        y_m=np.asarray(y_m, dtype=np.float64),
        z_m=np.asarray(z_m, dtype=np.float64),
        level_db=np.full(n, 80.0),
        center_frequency_hz=np.full(n, 2000.0),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 1.0),
        species_ids=SPECIES_IDS,
    )


def _disturbance_cfg(**overrides: float | bool) -> DisturbanceCfg:
    kwargs: dict = dict(
        enabled=True,
        behavioral_suppression=True,
        masking=True,
        suppression_amplitude=0.8,
        radius_m=30.0,
        recovery_time_s=120.0,
        vertical_scale_m=15.0,
    )
    kwargs.update(overrides)
    return DisturbanceCfg(**kwargs)


# ---------------------------------------------------------------------------
# exposure.py
# ---------------------------------------------------------------------------


class TestHorizontalDecay:
    def test_equals_one_at_zero_distance(self) -> None:
        assert horizontal_decay(0.0, radius_m=25.0) == pytest.approx(1.0)

    def test_decreasing_in_distance(self) -> None:
        d = np.array([0.0, 10.0, 20.0, 50.0, 100.0])
        decay = horizontal_decay(d, radius_m=25.0)
        assert np.all(np.diff(decay) < 0.0)

    def test_in_unit_interval(self) -> None:
        d = np.linspace(0.0, 500.0, 50)
        decay = horizontal_decay(d, radius_m=25.0)
        assert np.all(decay >= 0.0)
        assert np.all(decay <= 1.0)


class TestVerticalSensitivity:
    def test_equals_one_when_heights_equal(self) -> None:
        assert vertical_sensitivity(15.0, 15.0, vertical_scale_m=10.0) == pytest.approx(1.0)

    def test_decreasing_with_absolute_height_difference(self) -> None:
        dz = np.array([0.0, 2.0, 5.0, 10.0, 30.0])
        sens = vertical_sensitivity(dz, 0.0, vertical_scale_m=10.0)
        assert np.all(np.diff(sens) < 0.0)

    def test_symmetric_in_sign_of_difference(self) -> None:
        above = vertical_sensitivity(20.0, 15.0, vertical_scale_m=10.0)
        below = vertical_sensitivity(10.0, 15.0, vertical_scale_m=10.0)
        assert above == pytest.approx(below)

    def test_in_zero_one_interval(self) -> None:
        dz = np.linspace(-50.0, 50.0, 50)
        sens = vertical_sensitivity(dz, 0.0, vertical_scale_m=10.0)
        assert np.all(sens > 0.0)
        assert np.all(sens <= 1.0)


class TestExposureFactor:
    def test_in_unit_interval(self) -> None:
        d = np.linspace(0.0, 200.0, 20)
        z_src = np.linspace(0.0, 40.0, 20)
        exposure = exposure_factor(d, z_src, 10.0, radius_m=25.0, vertical_scale_m=15.0)
        assert np.all(exposure >= 0.0)
        assert np.all(exposure <= 1.0)

    def test_max_at_coincident_position_and_height(self) -> None:
        coincident = exposure_factor(0.0, 10.0, 10.0, radius_m=25.0, vertical_scale_m=15.0)
        assert coincident == pytest.approx(1.0)

        offset = exposure_factor(10.0, 20.0, 10.0, radius_m=25.0, vertical_scale_m=15.0)
        assert offset < coincident


# ---------------------------------------------------------------------------
# recovery.py
# ---------------------------------------------------------------------------


class TestRecoveryMultiplier:
    def test_equals_one_minus_amplitude_at_zero_elapsed(self) -> None:
        assert recovery_multiplier(0.0, amplitude=0.6, recovery_time_s=100.0) == pytest.approx(0.4)

    def test_approaches_one_at_long_elapsed(self) -> None:
        m = recovery_multiplier(1.0e6, amplitude=0.6, recovery_time_s=100.0)
        assert m == pytest.approx(1.0, abs=1e-6)

    def test_larger_recovery_time_slows_recovery(self) -> None:
        elapsed = 50.0
        fast = recovery_multiplier(elapsed, amplitude=0.6, recovery_time_s=50.0)
        slow = recovery_multiplier(elapsed, amplitude=0.6, recovery_time_s=500.0)
        assert slow < fast

    def test_in_bounds(self) -> None:
        elapsed = np.linspace(0.0, 1000.0, 50)
        m = recovery_multiplier(elapsed, amplitude=0.7, recovery_time_s=100.0)
        assert np.all(m >= 1.0 - 0.7 - 1e-9)
        assert np.all(m <= 1.0 + 1e-9)


class TestSuppressionAtElapsed:
    def test_equals_one_minus_recovery_multiplier(self) -> None:
        elapsed = np.array([0.0, 10.0, 100.0, 1000.0])
        amplitude = 0.6
        tau = 100.0
        suppressed = suppression_at_elapsed(elapsed, amplitude, tau)
        recovered = recovery_multiplier(elapsed, amplitude, tau)
        np.testing.assert_allclose(suppressed, 1.0 - recovered)

    def test_in_zero_amplitude_interval(self) -> None:
        elapsed = np.linspace(0.0, 500.0, 30)
        suppressed = suppression_at_elapsed(elapsed, amplitude=0.5, recovery_time_s=80.0)
        assert np.all(suppressed >= 0.0)
        assert np.all(suppressed <= 0.5 + 1e-9)


# ---------------------------------------------------------------------------
# suppression.py
# ---------------------------------------------------------------------------


class TestSuppressionProbability:
    def test_zero_before_platform_arrival(self) -> None:
        calls = _make_calls(
            x_m=np.array([0.0, 0.0]),
            y_m=np.array([0.0, 0.0]),
            z_m=np.array([5.0, 5.0]),
            t_s=np.array([0.0, 5.0]),
        )
        cfg = _disturbance_cfg()
        p = suppression_probability(
            calls,
            platform_x_m=0.0,
            platform_y_m=0.0,
            platform_z_m=5.0,
            arrival_time_s=10.0,
            cfg=cfg,
        )
        np.testing.assert_array_equal(p, np.zeros(2))

    def test_decreases_with_distance(self) -> None:
        calls = _make_calls(
            x_m=np.array([0.0, 20.0, 80.0]),
            y_m=np.array([0.0, 0.0, 0.0]),
            z_m=np.array([5.0, 5.0, 5.0]),
            t_s=np.array([10.0, 10.0, 10.0]),
        )
        cfg = _disturbance_cfg()
        p = suppression_probability(
            calls,
            platform_x_m=0.0,
            platform_y_m=0.0,
            platform_z_m=5.0,
            arrival_time_s=10.0,
            cfg=cfg,
        )
        assert p[0] > p[1] > p[2]

    def test_increases_with_amplitude(self) -> None:
        calls = _make_calls(
            x_m=np.array([5.0]), y_m=np.array([0.0]), z_m=np.array([5.0]), t_s=np.array([10.0])
        )
        low = suppression_probability(
            calls, 0.0, 0.0, 5.0, 10.0, _disturbance_cfg(suppression_amplitude=0.2)
        )
        high = suppression_probability(
            calls, 0.0, 0.0, 5.0, 10.0, _disturbance_cfg(suppression_amplitude=0.9)
        )
        assert high[0] > low[0]

    def test_in_zero_one_interval(self) -> None:
        rng = np.random.default_rng(0)
        n = 200
        calls = _make_calls(
            x_m=rng.uniform(-100, 100, n),
            y_m=rng.uniform(-100, 100, n),
            z_m=rng.uniform(0, 40, n),
            t_s=rng.uniform(-50, 500, n),
        )
        cfg = _disturbance_cfg(suppression_amplitude=1.0)
        p = suppression_probability(calls, 0.0, 0.0, 5.0, 0.0, cfg)
        assert np.all(p >= 0.0)
        assert np.all(p <= 1.0)


class TestApplySuppression:
    def test_zero_amplitude_is_identity(self) -> None:
        calls = _make_calls(
            x_m=np.array([0.0, 1.0]),
            y_m=np.array([0.0, 0.0]),
            z_m=np.array([5.0, 5.0]),
            t_s=np.array([10.0, 20.0]),
        )
        cfg = _disturbance_cfg(suppression_amplitude=0.0)
        gen = np.random.default_rng(1)
        out = apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, gen)
        assert len(out) == len(calls)
        np.testing.assert_array_equal(out.t_s, calls.t_s)
        np.testing.assert_array_equal(out.x_m, calls.x_m)

    def test_disabled_is_identity(self) -> None:
        calls = _make_calls(
            x_m=np.array([0.0]), y_m=np.array([0.0]), z_m=np.array([5.0]), t_s=np.array([10.0])
        )
        cfg = _disturbance_cfg(enabled=False)
        gen = np.random.default_rng(2)
        out = apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, gen)
        assert out is calls

    def test_behavioral_suppression_disabled_is_identity(self) -> None:
        calls = _make_calls(
            x_m=np.array([0.0]), y_m=np.array([0.0]), z_m=np.array([5.0]), t_s=np.array([10.0])
        )
        cfg = _disturbance_cfg(behavioral_suppression=False)
        gen = np.random.default_rng(3)
        out = apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, gen)
        assert out is calls

    def test_high_amplitude_close_platform_reduces_call_count_on_average(self) -> None:
        n = 2000
        calls = _make_calls(
            x_m=np.zeros(n),
            y_m=np.zeros(n),
            z_m=np.full(n, 5.0),
            t_s=np.full(n, 10.0),
        )
        cfg = _disturbance_cfg(suppression_amplitude=0.9, radius_m=30.0, recovery_time_s=120.0)
        gen = np.random.default_rng(4)
        out = apply_suppression(calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=gen)
        assert len(out) < len(calls)
        # near-coincident, elapsed=10s << tau=120s => near-full amplitude retained fraction
        retained_fraction = len(out) / len(calls)
        assert retained_fraction < 0.3

    def test_far_or_long_after_arrival_calls_mostly_retained(self) -> None:
        n = 1000
        calls_far = _make_calls(
            x_m=np.full(n, 500.0),
            y_m=np.zeros(n),
            z_m=np.full(n, 5.0),
            t_s=np.full(n, 10.0),
        )
        cfg = _disturbance_cfg(suppression_amplitude=0.9, radius_m=30.0, recovery_time_s=120.0)
        gen = np.random.default_rng(5)
        out_far = apply_suppression(calls_far, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=gen)
        assert len(out_far) / len(calls_far) > 0.95

        calls_late = _make_calls(
            x_m=np.zeros(n),
            y_m=np.zeros(n),
            z_m=np.full(n, 5.0),
            t_s=np.full(n, 10_000.0),
        )
        gen2 = np.random.default_rng(6)
        out_late = apply_suppression(
            calls_late, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=gen2
        )
        assert len(out_late) / len(calls_late) > 0.95

    def test_reproducible_given_gen_state(self) -> None:
        n = 100
        calls = _make_calls(
            x_m=np.zeros(n), y_m=np.zeros(n), z_m=np.full(n, 5.0), t_s=np.full(n, 10.0)
        )
        cfg = _disturbance_cfg(suppression_amplitude=0.7)
        out_a = apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, np.random.default_rng(42))
        out_b = apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, np.random.default_rng(42))
        np.testing.assert_array_equal(out_a.source_id, out_b.source_id)
        np.testing.assert_array_equal(out_a.t_s, out_b.t_s)

    def test_empty_callset_returns_empty(self) -> None:
        calls = CallSet.empty(SPECIES_IDS)
        cfg = _disturbance_cfg()
        gen = np.random.default_rng(7)
        out = apply_suppression(calls, 0.0, 0.0, 5.0, 0.0, cfg, gen)
        assert len(out) == 0

    def test_never_produces_more_calls_than_input(self) -> None:
        n = 500
        rng = np.random.default_rng(8)
        calls = _make_calls(
            x_m=rng.uniform(-50, 50, n),
            y_m=rng.uniform(-50, 50, n),
            z_m=rng.uniform(0, 30, n),
            t_s=rng.uniform(0, 100, n),
        )
        cfg = _disturbance_cfg(suppression_amplitude=1.0)
        gen = np.random.default_rng(9)
        out = apply_suppression(calls, 0.0, 0.0, 5.0, arrival_time_s=0.0, cfg=cfg, gen=gen)
        assert 0 <= len(out) <= len(calls)

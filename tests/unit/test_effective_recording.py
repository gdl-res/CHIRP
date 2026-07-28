"""Unit tests for the Milestone-6 effective-recording-time analytics.

Covers `forest_acoustics.disturbance.effective_recording`: the
window-integrated effective recording time / fraction, minimum settling
time, and recovery-curve convenience wrapper, per math-model doc §13.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.disturbance.effective_recording import (
    effective_recording_fraction,
    effective_recording_time_s,
    min_settling_time_s,
    recovery_curve,
)

# ---------------------------------------------------------------------------
# effective_recording_time_s
# ---------------------------------------------------------------------------


class TestEffectiveRecordingTimeS:
    def test_matches_closed_form_hand_computed(self) -> None:
        amplitude = 0.5
        tau = 100.0
        w = 20.0
        t_rec = 60.0
        expected = t_rec - amplitude * tau * (np.exp(-w / tau) - np.exp(-(w + t_rec) / tau))
        actual = effective_recording_time_s(t_rec, w, amplitude, tau)
        assert actual == pytest.approx(expected)

    def test_another_hand_computed_case(self) -> None:
        amplitude = 0.8
        tau = 30.0
        w = 0.0
        t_rec = 30.0
        expected = t_rec - amplitude * tau * (np.exp(-w / tau) - np.exp(-(w + t_rec) / tau))
        actual = effective_recording_time_s(t_rec, w, amplitude, tau)
        assert actual == pytest.approx(expected)
        # Sanity: with substantial amplitude and zero settling, effective
        # time must be strictly less than nominal.
        assert actual < t_rec

    def test_zero_amplitude_gives_full_recording_time(self) -> None:
        assert effective_recording_time_s(60.0, 10.0, 0.0, 120.0) == pytest.approx(60.0)

    def test_zero_recovery_time_gives_full_recording_time(self) -> None:
        assert effective_recording_time_s(60.0, 10.0, 0.9, 0.0) == pytest.approx(60.0)

    def test_negative_recovery_time_gives_full_recording_time(self) -> None:
        assert effective_recording_time_s(60.0, 10.0, 0.9, -5.0) == pytest.approx(60.0)

    def test_nonpositive_recording_time_gives_zero(self) -> None:
        assert effective_recording_time_s(0.0, 10.0, 0.5, 100.0) == 0.0
        assert effective_recording_time_s(-5.0, 10.0, 0.5, 100.0) == 0.0

    def test_large_settling_approaches_full_recording_time(self) -> None:
        t_eff = effective_recording_time_s(60.0, 1.0e6, 0.9, 120.0)
        assert t_eff == pytest.approx(60.0, abs=1e-6)

    def test_result_bounded_by_recording_time(self) -> None:
        for w in [0.0, 1.0, 10.0, 100.0, 1e5]:
            t_eff = effective_recording_time_s(60.0, w, 0.99, 50.0)
            assert 0.0 <= t_eff <= 60.0

    def test_increasing_in_settling_time(self) -> None:
        t_rec, amplitude, tau = 60.0, 0.7, 90.0
        ws = np.array([0.0, 10.0, 30.0, 60.0, 120.0])
        vals = [effective_recording_time_s(t_rec, w, amplitude, tau) for w in ws]
        assert np.all(np.diff(vals) >= -1e-12)

    def test_decreasing_in_amplitude(self) -> None:
        t_rec, w, tau = 60.0, 5.0, 90.0
        amps = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
        vals = [effective_recording_time_s(t_rec, w, a, tau) for a in amps]
        assert np.all(np.diff(vals) <= 1e-12)


# ---------------------------------------------------------------------------
# effective_recording_fraction
# ---------------------------------------------------------------------------


class TestEffectiveRecordingFraction:
    def test_in_unit_interval(self) -> None:
        frac = effective_recording_fraction(60.0, 5.0, 0.8, 90.0)
        assert 0.0 <= frac <= 1.0

    def test_matches_ratio_of_time_function(self) -> None:
        t_rec, w, amplitude, tau = 60.0, 5.0, 0.8, 90.0
        t_eff = effective_recording_time_s(t_rec, w, amplitude, tau)
        frac = effective_recording_fraction(t_rec, w, amplitude, tau)
        assert frac == pytest.approx(t_eff / t_rec)

    def test_nonpositive_recording_time_gives_one(self) -> None:
        assert effective_recording_fraction(0.0, 5.0, 0.8, 90.0) == 1.0
        assert effective_recording_fraction(-1.0, 5.0, 0.8, 90.0) == 1.0

    def test_increasing_in_settling_time(self) -> None:
        t_rec, amplitude, tau = 60.0, 0.7, 90.0
        ws = np.array([0.0, 10.0, 30.0, 60.0, 120.0])
        vals = [effective_recording_fraction(t_rec, w, amplitude, tau) for w in ws]
        assert np.all(np.diff(vals) >= -1e-12)

    def test_decreasing_in_amplitude(self) -> None:
        t_rec, w, tau = 60.0, 5.0, 90.0
        amps = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
        vals = [effective_recording_fraction(t_rec, w, a, tau) for a in amps]
        assert np.all(np.diff(vals) <= 1e-12)

    def test_approaches_one_at_large_settling(self) -> None:
        frac = effective_recording_fraction(60.0, 1.0e6, 0.9, 120.0)
        assert frac == pytest.approx(1.0, abs=1e-8)


# ---------------------------------------------------------------------------
# min_settling_time_s
# ---------------------------------------------------------------------------


class TestMinSettlingTimeS:
    def test_target_at_baseline_recovery_gives_zero(self) -> None:
        amplitude = 0.6
        # target == 1 - amplitude is exactly the recovery level at W = 0.
        assert min_settling_time_s(1.0 - amplitude, amplitude, 100.0) == 0.0

    def test_target_below_baseline_recovery_gives_zero(self) -> None:
        amplitude = 0.6
        assert min_settling_time_s(1.0 - amplitude - 0.1, amplitude, 100.0) == 0.0

    def test_higher_target_needs_more_settling(self) -> None:
        amplitude, tau = 0.9, 100.0
        w_low = min_settling_time_s(0.5, amplitude, tau)
        w_high = min_settling_time_s(0.8, amplitude, tau)
        assert w_high > w_low

    def test_monotone_in_target(self) -> None:
        amplitude, tau = 0.9, 100.0
        targets = np.array([0.2, 0.4, 0.6, 0.8, 0.95])
        ws = [min_settling_time_s(t, amplitude, tau) for t in targets]
        assert np.all(np.diff(ws) >= 0.0)

    def test_recovering_95_percent_needs_more_than_80_percent(self) -> None:
        amplitude, tau = 0.95, 100.0
        w80 = min_settling_time_s(0.80, amplitude, tau)
        w95 = min_settling_time_s(0.95, amplitude, tau)
        assert w95 > w80

    def test_zero_amplitude_gives_zero(self) -> None:
        assert min_settling_time_s(0.99, 0.0, 100.0) == 0.0

    def test_nonpositive_recovery_time_gives_zero(self) -> None:
        assert min_settling_time_s(0.99, 0.8, 0.0) == 0.0
        assert min_settling_time_s(0.99, 0.8, -1.0) == 0.0

    def test_never_negative(self) -> None:
        for target in [-0.5, 0.0, 0.3, 0.6, 0.999]:
            w = min_settling_time_s(target, 0.9, 100.0)
            assert w >= 0.0

    def test_matches_closed_form(self) -> None:
        amplitude, tau, target = 0.9, 50.0, 0.7
        expected = -tau * np.log((1.0 - target) / amplitude)
        actual = min_settling_time_s(target, amplitude, tau)
        assert actual == pytest.approx(expected)


# ---------------------------------------------------------------------------
# recovery_curve
# ---------------------------------------------------------------------------


class TestRecoveryCurve:
    def test_increasing_in_elapsed(self) -> None:
        elapsed = np.array([0.0, 10.0, 30.0, 60.0, 120.0, 300.0])
        curve = recovery_curve(0.8, 90.0, elapsed)
        assert np.all(np.diff(curve) >= 0.0)

    def test_bounded_in_one_minus_amplitude_to_one(self) -> None:
        amplitude = 0.7
        elapsed = np.linspace(0.0, 500.0, 50)
        curve = recovery_curve(amplitude, 90.0, elapsed)
        assert np.all(curve >= 1.0 - amplitude - 1e-12)
        assert np.all(curve <= 1.0 + 1e-12)

    def test_approaches_one_at_large_elapsed(self) -> None:
        curve = recovery_curve(0.8, 50.0, np.array([1e6]))
        assert curve[0] == pytest.approx(1.0, abs=1e-8)

    def test_equals_one_minus_amplitude_at_zero_elapsed(self) -> None:
        curve = recovery_curve(0.65, 50.0, np.array([0.0]))
        assert curve[0] == pytest.approx(0.35)

    def test_zero_recovery_time_step_function(self) -> None:
        amplitude = 0.5
        elapsed = np.array([0.0, 1e-9, 1.0, 10.0])
        curve = recovery_curve(amplitude, 0.0, elapsed)
        assert curve[0] == pytest.approx(1.0 - amplitude)
        assert np.all(curve[1:] == pytest.approx(1.0))

    def test_matches_recovery_multiplier_for_positive_tau(self) -> None:
        from forest_acoustics.disturbance.recovery import recovery_multiplier

        elapsed = np.linspace(0.0, 200.0, 25)
        amplitude, tau = 0.6, 80.0
        np.testing.assert_allclose(
            recovery_curve(amplitude, tau, elapsed),
            recovery_multiplier(elapsed, amplitude, tau),
        )

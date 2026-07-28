"""Unit tests for the Milestone-6 repeated-exposure / habituation analytics.

Covers `forest_acoustics.disturbance.repeated`: geometric habituation of the
suppression amplitude, and clamped cumulative suppression across multiple
overlapping disturbance passes, per math-model doc §7.6.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.disturbance.repeated import (
    cumulative_suppression,
    habituated_amplitude,
)

# ---------------------------------------------------------------------------
# habituated_amplitude
# ---------------------------------------------------------------------------


class TestHabituatedAmplitude:
    def test_equals_base_at_zero_exposures(self) -> None:
        assert habituated_amplitude(0.8, 0.0, 0.2) == pytest.approx(0.8)

    def test_equals_base_at_zero_habituation_rate(self) -> None:
        assert habituated_amplitude(0.8, 5.0, 0.0) == pytest.approx(0.8)

    def test_decreases_with_more_exposures(self) -> None:
        base, eta = 0.8, 0.3
        ns = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
        vals = [habituated_amplitude(base, n, eta) for n in ns]
        assert np.all(np.diff(vals) <= 0.0)
        # Strictly decreasing for eta > 0 and increasing n.
        assert vals[0] > vals[-1]

    def test_decreases_with_higher_habituation_rate(self) -> None:
        base, n = 0.8, 4.0
        etas = np.array([0.0, 0.1, 0.3, 0.5, 1.0])
        vals = [habituated_amplitude(base, n, eta) for eta in etas]
        assert np.all(np.diff(vals) <= 0.0)
        assert vals[0] > vals[-1]

    def test_bounded_in_zero_to_base(self) -> None:
        base = 0.75
        for n in [0.0, 1.0, 10.0, 100.0]:
            for eta in [0.0, 0.1, 1.0, 5.0]:
                v = habituated_amplitude(base, n, eta)
                assert 0.0 <= v <= base

    def test_matches_closed_form(self) -> None:
        base, n, eta = 0.9, 3.0, 0.25
        expected = base * np.exp(-eta * n)
        assert habituated_amplitude(base, n, eta) == pytest.approx(expected)

    def test_zero_base_amplitude_stays_zero(self) -> None:
        assert habituated_amplitude(0.0, 5.0, 0.3) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# cumulative_suppression
# ---------------------------------------------------------------------------


class TestCumulativeSuppression:
    def test_single_pass_equals_direct_suppression(self) -> None:
        amplitude, tau = 0.7, 100.0
        exposure = 0.8
        elapsed = 20.0
        expected = amplitude * exposure * np.exp(-elapsed / tau)
        actual = cumulative_suppression([exposure], [elapsed], amplitude, tau)
        assert actual == pytest.approx(expected)

    def test_increases_with_more_simultaneous_passes(self) -> None:
        amplitude, tau = 0.3, 100.0
        one_pass = cumulative_suppression([0.5], [10.0], amplitude, tau)
        two_passes = cumulative_suppression([0.5, 0.5], [10.0, 10.0], amplitude, tau)
        three_passes = cumulative_suppression([0.5, 0.5, 0.5], [10.0, 10.0, 10.0], amplitude, tau)
        assert one_pass < two_passes <= 1.0
        assert two_passes <= three_passes <= 1.0

    def test_never_exceeds_one_with_many_strong_overlapping_passes(self) -> None:
        amplitude, tau = 0.9, 100.0
        n_passes = 50
        exposure_factors = np.full(n_passes, 0.95)
        elapsed_times = np.zeros(n_passes)  # all at maximal (zero-elapsed) suppression
        total = cumulative_suppression(exposure_factors, elapsed_times, amplitude, tau)
        assert total <= 1.0
        assert total >= 0.0

    def test_clamped_total_yields_nonnegative_retained_fraction(self) -> None:
        amplitude, tau = 1.0, 100.0
        n_passes = 20
        exposure_factors = np.ones(n_passes)
        elapsed_times = np.zeros(n_passes)
        total = cumulative_suppression(exposure_factors, elapsed_times, amplitude, tau)
        retained = 1.0 - total
        assert retained >= 0.0

    def test_zero_passes_gives_zero(self) -> None:
        assert cumulative_suppression([], [], 0.8, 100.0) == 0.0

    def test_bounded_in_unit_interval(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            n = rng.integers(1, 10)
            exposure_factors = rng.uniform(0.0, 1.0, size=n)
            elapsed_times = rng.uniform(0.0, 500.0, size=n)
            amplitude = rng.uniform(0.0, 1.0)
            tau = rng.uniform(1.0, 200.0)
            total = cumulative_suppression(exposure_factors, elapsed_times, amplitude, tau)
            assert 0.0 <= total <= 1.0

    def test_decays_with_elapsed_time(self) -> None:
        amplitude, tau = 0.5, 50.0
        near = cumulative_suppression([0.6], [0.0], amplitude, tau)
        far = cumulative_suppression([0.6], [200.0], amplitude, tau)
        assert near > far >= 0.0

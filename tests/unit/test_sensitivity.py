"""Tests for variance-based (Sobol) global sensitivity analysis.

Uses two analytic functions with known closed-form Sobol indices:

- the Ishigami function (the standard Sobol benchmark, nonlinear with a
  strong interaction term), and
- an additive linear function (no interactions: first-order == total-order
  exactly in the population limit).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forest_acoustics.experiments.sensitivity import (
    SobolResult,
    analyze_sobol,
    sobol_indices,
    sobol_sample,
)

# --- Ishigami function: f = sin(x1) + a*sin(x2)^2 + b*x3^4*sin(x1) ---------
# Standard benchmark with a=7, b=0.1 and x_i ~ U(-pi, pi). Analytic indices
# (see Saltelli et al., "Global Sensitivity Analysis: The Primer", 2008):
#   S1 ~= 0.3139, S2 ~= 0.4424, S3 = 0.0
#   ST1 ~= 0.5576, ST2 ~= 0.4424, ST3 ~= 0.2436
_ISHIGAMI_A = 7.0
_ISHIGAMI_B = 0.1
_ISHIGAMI_S1 = 0.3139
_ISHIGAMI_S2 = 0.4424
_ISHIGAMI_S3 = 0.0
_ISHIGAMI_ST1 = 0.5576
_ISHIGAMI_ST2 = 0.4424
_ISHIGAMI_ST3 = 0.2436


def _ishigami(x: np.ndarray) -> float:
    x1, x2, x3 = x
    return float(np.sin(x1) + _ISHIGAMI_A * np.sin(x2) ** 2 + _ISHIGAMI_B * x3**4 * np.sin(x1))


@pytest.fixture(scope="module")
def ishigami_result() -> SobolResult:
    bounds = [(-np.pi, np.pi)] * 3
    return analyze_sobol(
        _ishigami,
        bounds,
        ["x1", "x2", "x3"],
        n_base=16384,
        seed=42,
    )


def test_ishigami_first_order_recovered(ishigami_result: SobolResult) -> None:
    s1, s2, s3 = ishigami_result.first_order
    assert s1 == pytest.approx(_ISHIGAMI_S1, abs=0.08)
    assert s2 == pytest.approx(_ISHIGAMI_S2, abs=0.08)
    assert s3 == pytest.approx(_ISHIGAMI_S3, abs=0.08)


def test_ishigami_total_order_recovered(ishigami_result: SobolResult) -> None:
    st1, st2, st3 = ishigami_result.total_order
    assert st1 == pytest.approx(_ISHIGAMI_ST1, abs=0.08)
    assert st2 == pytest.approx(_ISHIGAMI_ST2, abs=0.08)
    assert st3 == pytest.approx(_ISHIGAMI_ST3, abs=0.08)


def test_ishigami_x3_negligible_first_order_but_real_total_order(
    ishigami_result: SobolResult,
) -> None:
    """x3 has ~zero first-order effect but a substantial interaction (total) effect."""
    s3 = ishigami_result.first_order[2]
    st3 = ishigami_result.total_order[2]
    assert s3 < 0.1
    assert st3 > 0.15
    assert st3 > s3


def test_ishigami_as_dataframe(ishigami_result: SobolResult) -> None:
    df = ishigami_result.as_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["param", "first_order", "total_order"]
    assert list(df["param"]) == ["x1", "x2", "x3"]
    assert len(df) == 3


# --- Additive linear function: f = c1*x1 + c2*x2, x_i ~ U(0, 1) -----------
# No interaction terms, so first-order == total-order (in the population
# limit) and S1/S2 = c1^2 / c2^2 (equal-variance uniform inputs).


def test_linear_first_order_matches_total_order_no_interactions() -> None:
    c1, c2 = 3.0, 1.0

    def linear(x: np.ndarray) -> float:
        return float(c1 * x[0] + c2 * x[1])

    result = analyze_sobol(
        linear,
        [(0.0, 1.0), (0.0, 1.0)],
        ["x1", "x2"],
        n_base=8192,
        seed=7,
    )
    # No interactions: first-order and total-order should closely agree.
    np.testing.assert_allclose(result.first_order, result.total_order, atol=0.05)
    # Indices should sum close to 1 (no interaction "missing" variance).
    assert result.first_order.sum() == pytest.approx(1.0, abs=0.08)


def test_linear_dominant_parameter_has_larger_index() -> None:
    c1, c2 = 5.0, 1.0  # c1^2 / c2^2 = 25: x1 should dominate the variance.

    def linear(x: np.ndarray) -> float:
        return float(c1 * x[0] + c2 * x[1])

    result = analyze_sobol(
        linear,
        [(0.0, 1.0), (0.0, 1.0)],
        ["x1", "x2"],
        n_base=8192,
        seed=11,
    )
    s1, s2 = result.first_order
    st1, st2 = result.total_order
    assert s1 > s2
    assert st1 > st2
    # Expected ratio S1/S2 ~= c1^2/c2^2 = 25 (equal-range uniform inputs).
    expected_ratio = (c1**2) / (c2**2)
    assert s1 / s2 == pytest.approx(expected_ratio, rel=0.35)


# --- sobol_sample: shapes and AB_i column-swap construction ----------------


def test_sobol_sample_shapes() -> None:
    bounds = [(0.0, 1.0), (-2.0, 2.0), (10.0, 20.0)]
    n_base = 50
    a, b, ab = sobol_sample(bounds, n_base, seed=0)

    assert a.shape == (n_base, 3)
    assert b.shape == (n_base, 3)
    assert len(ab) == 3
    for ab_i in ab:
        assert ab_i.shape == (n_base, 3)


def test_sobol_sample_within_bounds() -> None:
    bounds = [(0.0, 1.0), (-2.0, 2.0), (10.0, 20.0)]
    a, b, ab = sobol_sample(bounds, 200, seed=1)
    for matrix in [a, b, *ab]:
        for j, (low, high) in enumerate(bounds):
            assert np.all(matrix[:, j] >= low)
            assert np.all(matrix[:, j] <= high)


def test_sobol_sample_ab_matrices_swap_exactly_one_column() -> None:
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    n_base = 30
    a, b, ab = sobol_sample(bounds, n_base, seed=2)

    for i, ab_i in enumerate(ab):
        for j in range(len(bounds)):
            if j == i:
                np.testing.assert_array_equal(ab_i[:, j], b[:, j])
            else:
                np.testing.assert_array_equal(ab_i[:, j], a[:, j])


def test_sobol_sample_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError):
        sobol_sample([(1.0, 0.0)], 10)  # high < low
    with pytest.raises(ValueError):
        sobol_sample([], 10)  # no parameters
    with pytest.raises(ValueError):
        sobol_sample([(0.0, 1.0)], 0)  # n_base <= 0


# --- Determinism ------------------------------------------------------------


def test_sobol_sample_deterministic_with_same_seed() -> None:
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    a1, b1, ab1 = sobol_sample(bounds, 40, seed=123)
    a2, b2, ab2 = sobol_sample(bounds, 40, seed=123)

    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(b1, b2)
    for ab_i1, ab_i2 in zip(ab1, ab2, strict=True):
        np.testing.assert_array_equal(ab_i1, ab_i2)


def test_sobol_sample_different_seeds_differ() -> None:
    bounds = [(0.0, 1.0), (0.0, 1.0)]
    a1, _, _ = sobol_sample(bounds, 40, seed=1)
    a2, _, _ = sobol_sample(bounds, 40, seed=2)
    assert not np.array_equal(a1, a2)


def test_analyze_sobol_deterministic_with_same_seed() -> None:
    def linear(x: np.ndarray) -> float:
        return float(2.0 * x[0] + x[1])

    result1 = analyze_sobol(linear, [(0.0, 1.0), (0.0, 1.0)], ["x1", "x2"], n_base=64, seed=5)
    result2 = analyze_sobol(linear, [(0.0, 1.0), (0.0, 1.0)], ["x1", "x2"], n_base=64, seed=5)

    np.testing.assert_array_equal(result1.first_order, result2.first_order)
    np.testing.assert_array_equal(result1.total_order, result2.total_order)
    assert result1.n_base == result2.n_base == 64


# --- sobol_indices: direct estimator unit test ------------------------------


def test_sobol_indices_zero_variance_returns_zero_indices() -> None:
    n_base = 10
    y_a = np.full(n_base, 5.0)
    y_b = np.full(n_base, 5.0)
    y_ab = [np.full(n_base, 5.0) for _ in range(3)]

    first_order, total_order = sobol_indices(y_a, y_b, y_ab)

    np.testing.assert_array_equal(first_order, np.zeros(3))
    np.testing.assert_array_equal(total_order, np.zeros(3))


def test_sobol_indices_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        sobol_indices(np.zeros(10), np.zeros(11), [np.zeros(10)])

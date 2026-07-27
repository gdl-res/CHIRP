"""Unit tests for `forest_acoustics.inference`: naive detection-history
summaries, single-season occupancy MLE, and species-richness metrics.
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.inference.detection_history import detected_any, naive_occupancy
from forest_acoustics.inference.occupancy import fit_occupancy
from forest_acoustics.inference.richness import (
    observed_richness,
    richness_recall,
    true_richness,
)
from forest_acoustics.simulation.records import DetectionHistory


def _synthetic_history(
    rng: np.random.Generator,
    intercept: float,
    beta: float,
    p_detect: float,
    n_sites: int = 60,
    n_occasions: int = 8,
) -> tuple[DetectionHistory, np.ndarray]:
    """Simulate one species' detection history from a known occupancy model.

    Returns the history (with a single species) plus the true per-site
    occupancy probability implied by ``intercept``/``beta``, for reference.
    """
    cov = rng.uniform(-1.0, 1.0, size=n_sites)
    logit_psi = intercept + beta * cov
    psi = 1.0 / (1.0 + np.exp(-logit_psi))
    z = rng.uniform(size=n_sites) < psi
    y = np.zeros((n_sites, n_occasions), dtype=np.int64)
    for j in range(n_sites):
        if z[j]:
            y[j, :] = rng.uniform(size=n_occasions) < p_detect
    y_sjk = y[np.newaxis, :, :]
    history = DetectionHistory(
        y=y_sjk,
        species_ids=["sp0"],
        site_id=np.arange(n_sites, dtype=np.int64),
        occasion_time_s=np.arange(n_occasions, dtype=np.float64) * 600.0,
        z_true=z[np.newaxis, :],
        site_habitat_covariate=cov,
        guild_vertical_mean_m=np.array([5.0]),
    )
    return history, psi


# ---------------------------------------------------------------------------
# detection_history
# ---------------------------------------------------------------------------


def test_detected_any_shapes_and_values() -> None:
    y_sjk = np.array(
        [
            [[0, 0, 0], [1, 0, 0]],  # species 0: site0 never, site1 detected once
            [[0, 0, 0], [0, 0, 0]],  # species 1: never detected
        ]
    )
    any_sj = detected_any(y_sjk)
    assert any_sj.shape == (2, 2)
    assert any_sj.dtype == np.bool_
    np.testing.assert_array_equal(any_sj, np.array([[False, True], [False, False]]))

    # (J, K) input (single species) collapses to (J,).
    any_j = detected_any(y_sjk[0])
    np.testing.assert_array_equal(any_j, np.array([False, True]))


def test_naive_occupancy_fraction_of_sites() -> None:
    y_sjk = np.array(
        [
            [[1, 0], [0, 0], [1, 1]],  # species 0: 2 of 3 sites detected
            [[0, 0], [0, 0], [0, 0]],  # species 1: 0 of 3 sites detected
        ]
    )
    result = naive_occupancy(y_sjk)
    np.testing.assert_allclose(result, np.array([2.0 / 3.0, 0.0]))


# ---------------------------------------------------------------------------
# occupancy MLE
# ---------------------------------------------------------------------------


def test_fit_occupancy_recovers_known_parameters_with_good_data() -> None:
    rng = np.random.default_rng(20260726)
    true_intercept, true_beta, true_p = 0.5, 1.2, 0.6
    history, psi_true = _synthetic_history(
        rng, true_intercept, true_beta, true_p, n_sites=150, n_occasions=10
    )
    est = fit_occupancy(history.y[0], history.site_habitat_covariate)

    assert est.converged
    assert abs(est.p_detect - true_p) < 0.1
    assert abs(est.habitat_coef - true_beta) < 0.6
    np.testing.assert_allclose(est.psi_hat, psi_true, atol=0.25)
    # psi_hat must be valid probabilities.
    assert np.all(est.psi_hat >= 0.0) and np.all(est.psi_hat <= 1.0)


def test_fit_occupancy_higher_true_p_gives_higher_p_hat() -> None:
    rng_low = np.random.default_rng(1)
    rng_high = np.random.default_rng(1)
    history_low, _ = _synthetic_history(
        rng_low, 0.5, 0.0, p_detect=0.2, n_sites=200, n_occasions=10
    )
    history_high, _ = _synthetic_history(
        rng_high, 0.5, 0.0, p_detect=0.85, n_sites=200, n_occasions=10
    )
    est_low = fit_occupancy(history_low.y[0], history_low.site_habitat_covariate)
    est_high = fit_occupancy(history_high.y[0], history_high.site_habitat_covariate)

    assert est_high.p_detect > est_low.p_detect


def test_fit_occupancy_degenerate_all_zero_falls_back_to_naive() -> None:
    n_sites, n_occasions = 20, 5
    y_species = np.zeros((n_sites, n_occasions), dtype=np.int64)
    cov = np.linspace(-1.0, 1.0, n_sites)

    est = fit_occupancy(y_species, cov)

    assert est.converged is False
    assert est.p_detect == 0.0
    np.testing.assert_array_equal(est.psi_hat, np.zeros(n_sites))


def test_estimate_occupancy_all_returns_one_per_species() -> None:
    rng = np.random.default_rng(42)
    history, _ = _synthetic_history(rng, 0.0, 0.5, 0.5, n_sites=40, n_occasions=6)
    # Duplicate into a 2-species history to check the per-species loop.
    y2 = np.concatenate([history.y, history.y], axis=0)
    z2 = np.concatenate([history.z_true, history.z_true], axis=0)
    history2 = DetectionHistory(
        y=y2,
        species_ids=["sp0", "sp1"],
        site_id=history.site_id,
        occasion_time_s=history.occasion_time_s,
        z_true=z2,
        site_habitat_covariate=history.site_habitat_covariate,
        guild_vertical_mean_m=np.array([5.0, 5.0]),
    )
    from forest_acoustics.inference.occupancy import estimate_occupancy_all

    estimates = estimate_occupancy_all(history2)
    assert len(estimates) == 2
    np.testing.assert_allclose(estimates[0].psi_hat, estimates[1].psi_hat)


# ---------------------------------------------------------------------------
# richness
# ---------------------------------------------------------------------------


def test_observed_richness_counts_species_detected_anywhere() -> None:
    y_sjk = np.zeros((3, 4, 2), dtype=np.int64)
    y_sjk[0, 2, 1] = 1  # species 0 detected once
    y_sjk[2, 0, 0] = 1  # species 2 detected once
    assert observed_richness(y_sjk) == 2


def test_true_richness_counts_species_occupying_any_site() -> None:
    z_true = np.array(
        [
            [False, False, True],
            [False, False, False],
            [True, True, True],
        ]
    )
    assert true_richness(z_true) == 2


def test_richness_recall_ratio_and_div0_guard() -> None:
    y_sjk = np.zeros((2, 3, 2), dtype=np.int64)
    y_sjk[0, 0, 0] = 1
    z_true = np.array([[True, False, False], [False, False, False]])
    assert richness_recall(y_sjk, z_true) == 1.0  # observed=1, true=1

    z_true_zero = np.zeros((2, 3), dtype=bool)
    assert richness_recall(y_sjk, z_true_zero) == 0.0

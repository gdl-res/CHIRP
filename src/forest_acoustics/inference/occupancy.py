"""Single-season occupancy estimation (MacKenzie et al. 2002), constant detection.

Model
-----
For a single species, site ``j in 1..J`` has a latent occupancy state
``z_j in {0, 1}`` with

    logit(psi_j) = intercept + habitat_coef * habitat_covariate_j

Given occupancy, each of the ``K`` sampling occasions independently detects
the species with constant probability ``p`` (``logit(p) = logit_p``). Let
``n_j`` be the number of occasions with a detection at site ``j``. The
per-site marginal likelihood (integrating out the unobserved ``z_j``) is

    L_j = psi_j * p**n_j * (1 - p)**(K - n_j) + 1{n_j == 0} * (1 - psi_j)

The second term only applies to sites with zero detections, where the
species could either be present-but-undetected or truly absent. The total
log-likelihood is ``sum_j log(L_j)``, maximized over
``(intercept, habitat_coef, logit_p)``.

No ``scipy`` is available, so the maximization uses a hand-rolled
Nelder-Mead simplex search (Nelder & Mead 1965) with multiple restarts to
reduce sensitivity to local optima and to the (unidentifiable) degenerate
region where every site has zero detections.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from forest_acoustics.simulation.records import DetectionHistory

_EPS = 1e-10
# Multi-start grid for (intercept, habitat_coef); logit(p) starts are derived
# per-fit from the naive detection frequency (see `_logit_p_starts`).
_INTERCEPT_STARTS = (-2.0, 0.0, 2.0)
_HABITAT_COEF_STARTS = (-1.0, 0.0, 1.0)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1.0 - _EPS)
    return float(np.log(p / (1.0 - p)))


def _neg_loglik(params: np.ndarray, n_j: np.ndarray, k_occasions: int, cov: np.ndarray) -> float:
    intercept, beta, logit_p = params
    psi = np.clip(_sigmoid(intercept + beta * cov), _EPS, 1.0 - _EPS)
    p = np.clip(_sigmoid(logit_p), _EPS, 1.0 - _EPS)
    zero_mask = n_j == 0
    site_lik = psi * (p**n_j) * ((1.0 - p) ** (k_occasions - n_j))
    site_lik = site_lik + np.where(zero_mask, 1.0 - psi, 0.0)
    site_lik = np.clip(site_lik, _EPS, None)
    return float(-np.sum(np.log(site_lik)))


def _nelder_mead(
    func: Callable[[np.ndarray], float],
    x0: np.ndarray,
    max_iter: int = 400,
    f_tol: float = 1e-9,
    x_tol: float = 1e-8,
) -> tuple[np.ndarray, float, bool]:
    """Minimize a scalar function of a small parameter vector.

    Standard Nelder-Mead simplex search (Nelder & Mead, 1965), implemented
    directly since ``scipy.optimize`` is unavailable in this environment.

    Returns
    -------
    tuple
        ``(best_x, best_f, converged)`` where ``converged`` is ``True`` if
        the simplex shrank below tolerance before ``max_iter`` was reached.
    """
    n = len(x0)
    alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

    simplex = [np.asarray(x0, dtype=float)]
    for i in range(n):
        vertex = np.asarray(x0, dtype=float).copy()
        step = 0.5 if vertex[i] == 0.0 else 0.5 * abs(vertex[i])
        vertex[i] += step
        simplex.append(vertex)
    simplex_arr = np.array(simplex)
    f_vals = np.array([func(v) for v in simplex_arr])

    converged = False
    for _ in range(max_iter):
        order = np.argsort(f_vals)
        simplex_arr = simplex_arr[order]
        f_vals = f_vals[order]

        spread = np.max(np.abs(simplex_arr - simplex_arr[0]))
        if np.std(f_vals) < f_tol and spread < x_tol:
            converged = True
            break

        centroid = simplex_arr[:-1].mean(axis=0)
        worst = simplex_arr[-1]

        xr = centroid + alpha * (centroid - worst)
        fr = func(xr)

        if f_vals[0] <= fr < f_vals[-2]:
            simplex_arr[-1], f_vals[-1] = xr, fr
        elif fr < f_vals[0]:
            xe = centroid + gamma * (xr - centroid)
            fe = func(xe)
            if fe < fr:
                simplex_arr[-1], f_vals[-1] = xe, fe
            else:
                simplex_arr[-1], f_vals[-1] = xr, fr
        else:
            xc = centroid + rho * (worst - centroid)
            fc = func(xc)
            if fc < f_vals[-1]:
                simplex_arr[-1], f_vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex_arr[i] = simplex_arr[0] + sigma * (simplex_arr[i] - simplex_arr[0])
                    f_vals[i] = func(simplex_arr[i])

    order = np.argsort(f_vals)
    return simplex_arr[order[0]], float(f_vals[order[0]]), converged


@dataclass
class OccupancyEstimate:
    """Result of fitting the single-season constant-``p`` occupancy model.

    Attributes
    ----------
    intercept:
        MLE of the occupancy-logit intercept.
    habitat_coef:
        MLE of the occupancy-logit habitat-covariate slope.
    p_detect:
        MLE of the (constant) per-occasion detection probability.
    psi_hat:
        Per-site occupancy probability implied by the fitted logit,
        shape ``(J,)``.
    converged:
        Whether the optimizer reported convergence. ``False`` for the
        degenerate all-zero-detections case (see module docstring); the
        naive-occupancy fallback is used for ``psi_hat`` in that case.
    loglik:
        Log-likelihood at the returned parameter values.
    """

    intercept: float
    habitat_coef: float
    p_detect: float
    psi_hat: np.ndarray
    converged: bool
    loglik: float


def fit_occupancy(y_species: np.ndarray, habitat_covariate: np.ndarray) -> OccupancyEstimate:
    """Fit the single-season occupancy model for one species.

    Parameters
    ----------
    y_species:
        Detection array of shape ``(J, K)`` for a single species.
    habitat_covariate:
        Per-site habitat covariate, shape ``(J,)``.

    Returns
    -------
    OccupancyEstimate
    """
    y_species = np.asarray(y_species)
    if y_species.ndim != 2:
        raise ValueError(f"y_species must have shape (J, K), got ndim={y_species.ndim}")
    cov = np.asarray(habitat_covariate, dtype=float)
    j_sites, k_occasions = y_species.shape
    if cov.shape != (j_sites,):
        raise ValueError(f"habitat_covariate must have shape ({j_sites},), got {cov.shape}")

    n_j = y_species.astype(np.int64).sum(axis=1)

    # Degenerate case: zero detections everywhere. Occupancy and detection
    # probability are not jointly identifiable (any psi combined with
    # p -> 0 fits equally well); fall back to the naive (all-zero) estimate
    # rather than reporting a spurious MLE.
    if n_j.sum() == 0:
        return OccupancyEstimate(
            intercept=0.0,
            habitat_coef=0.0,
            p_detect=0.0,
            psi_hat=np.zeros(j_sites, dtype=float),
            converged=False,
            loglik=0.0,
        )

    naive_p_guess = float(np.clip(n_j.sum() / (j_sites * k_occasions), _EPS, 1.0 - _EPS))
    logit_p_starts = (
        _logit(naive_p_guess),
        _logit(naive_p_guess) - 1.5,
        _logit(naive_p_guess) + 1.5,
    )

    def objective(params: np.ndarray) -> float:
        return _neg_loglik(params, n_j, k_occasions, cov)

    best_x: np.ndarray | None = None
    best_f = np.inf
    best_converged = False
    for intercept0 in _INTERCEPT_STARTS:
        for beta0 in _HABITAT_COEF_STARTS:
            for logit_p0 in logit_p_starts:
                x0 = np.array([intercept0, beta0, logit_p0], dtype=float)
                x_opt, f_opt, converged = _nelder_mead(objective, x0)
                if f_opt < best_f:
                    best_f = f_opt
                    best_x = x_opt
                    best_converged = converged

    assert best_x is not None
    intercept, beta, logit_p = best_x
    p_detect = float(_sigmoid(logit_p))
    psi_hat = np.asarray(_sigmoid(intercept + beta * cov), dtype=float)

    return OccupancyEstimate(
        intercept=float(intercept),
        habitat_coef=float(beta),
        p_detect=p_detect,
        psi_hat=psi_hat,
        converged=bool(best_converged),
        loglik=float(-best_f),
    )


def estimate_occupancy_all(history: DetectionHistory) -> list[OccupancyEstimate]:
    """Fit the occupancy model independently for every species in a history.

    Parameters
    ----------
    history:
        A :class:`forest_acoustics.simulation.records.DetectionHistory`.
    """
    cov = history.site_habitat_covariate
    return [fit_occupancy(history.y[s], cov) for s in range(history.n_species)]


__all__ = ["OccupancyEstimate", "estimate_occupancy_all", "fit_occupancy"]

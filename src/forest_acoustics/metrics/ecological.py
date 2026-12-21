"""Ecological (species-detection and occupancy-error) metrics.

All functions are pure and take their inputs as explicit arrays -- truth
arrays (``z_true``, ``psi_true_sj``, ``true_habitat_coef``, ...) are
supplied by the caller (the simulator, which has access to latent state)
rather than assumed to live on
:class:`forest_acoustics.simulation.records.DetectionHistory` itself.
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.inference.detection_history import detected_any
from forest_acoustics.inference.richness import (
    observed_richness,
    richness_recall,
    true_richness,
)
from forest_acoustics.simulation.records import DetectionHistory


def occupancy_rmse(psi_hat_sj: np.ndarray, psi_true_sj: np.ndarray) -> float:
    """Root-mean-square error between estimated and true occupancy probability.

    Computed over all species x site cells (eq. 124, generalized to a
    species x site grid rather than a single species).

    Parameters
    ----------
    psi_hat_sj, psi_true_sj:
        Arrays of the same shape (typically ``(S, J)``, but any matching
        shape is accepted).
    """
    psi_hat_sj = np.asarray(psi_hat_sj, dtype=float)
    psi_true_sj = np.asarray(psi_true_sj, dtype=float)
    if psi_hat_sj.shape != psi_true_sj.shape:
        raise ValueError(
            f"shape mismatch: psi_hat_sj {psi_hat_sj.shape} vs psi_true_sj {psi_true_sj.shape}"
        )
    return float(np.sqrt(np.mean((psi_hat_sj - psi_true_sj) ** 2)))


def rare_species_detection_probability(y: np.ndarray, rare_mask: np.ndarray) -> float:
    """Fraction of "rare" species detected at least once, anywhere.

    Parameters
    ----------
    y:
        Detection array, shape ``(S, J, K)``.
    rare_mask:
        Boolean array of shape ``(S,)`` flagging which species are
        considered rare.

    Returns
    -------
    float
        Fraction of rare species with at least one detection. Returns
        ``0.0`` (documented fallback) if ``rare_mask`` flags no species.
    """
    y = np.asarray(y)
    rare_mask = np.asarray(rare_mask, dtype=bool)
    if rare_mask.sum() == 0:
        return 0.0
    detected_per_species = np.asarray(y.astype(bool).any(axis=(1, 2)))
    return float(detected_per_species[rare_mask].mean())


def false_absence_rate(y: np.ndarray, z_true: np.ndarray) -> float:
    """Fraction of truly-occupied (species, site) cells with zero detections.

    Parameters
    ----------
    y:
        Detection array, shape ``(S, J, K)``.
    z_true:
        True latent occupancy, shape ``(S, J)``.

    Returns
    -------
    float
        Returns ``0.0`` (documented fallback) if no (species, site) cell is
        truly occupied.
    """
    occupied = np.asarray(z_true, dtype=bool)
    n_occupied = int(occupied.sum())
    if n_occupied == 0:
        return 0.0
    detected_sj = detected_any(y)
    false_absent = occupied & ~detected_sj
    return float(false_absent.sum() / n_occupied)


def _high_low_masks(
    guild_vertical_mean_m: np.ndarray, split_m: float
) -> tuple[np.ndarray, np.ndarray]:
    heights = np.asarray(guild_vertical_mean_m, dtype=float)
    high_mask = heights >= split_m
    low_mask = ~high_mask
    return high_mask, low_mask


def canopy_ground_detection_ratio(
    y: np.ndarray, guild_vertical_mean_m: np.ndarray, split_m: float
) -> float:
    """Ratio of total detections from high (canopy-and-above) vs. low guilds.

    Guilds with ``guild_vertical_mean_m >= split_m`` are "high"; the rest are
    "low" (eq. 130).

    Parameters
    ----------
    y:
        Detection array, shape ``(S, J, K)``.
    guild_vertical_mean_m:
        Per-species/guild mean source height above ground, shape ``(S,)``.
    split_m:
        Height threshold separating "low" from "high" guilds.

    Returns
    -------
    float
        ``total_high / total_low``. If ``total_low`` is zero, returns
        ``float("inf")`` when there are high-guild detections, else ``0.0``
        (documented fallback for an otherwise-undefined ratio).
    """
    high_mask, low_mask = _high_low_masks(guild_vertical_mean_m, split_m)
    y = np.asarray(y)
    total_high = float(y[high_mask].sum())
    total_low = float(y[low_mask].sum())
    if total_low == 0.0:
        return float("inf") if total_high > 0.0 else 0.0
    return total_high / total_low


def vertical_guild_bias(
    y: np.ndarray,
    z_true: np.ndarray,
    guild_vertical_mean_m: np.ndarray,
    split_m: float,
) -> float:
    """Bias in the observed vertical-detection ratio relative to true occupancy.

    Defined as::

        (observed canopy/ground detection-count ratio)
        - (true canopy/ground occupied-site-count ratio)

    where "canopy" (high) and "ground" (low) guilds are split at
    ``split_m`` on ``guild_vertical_mean_m`` (eq. 131). A positive value
    means high-guild species are over-represented in detections relative to
    their true occupancy; a negative value means they are under-represented.

    Uses the same zero-denominator fallback convention as
    :func:`canopy_ground_detection_ratio` for both the observed and true
    ratios.
    """
    observed_ratio = canopy_ground_detection_ratio(y, guild_vertical_mean_m, split_m)

    high_mask, low_mask = _high_low_masks(guild_vertical_mean_m, split_m)
    z_true = np.asarray(z_true, dtype=bool)
    true_high = float(z_true[high_mask].sum())
    true_low = float(z_true[low_mask].sum())
    if true_low == 0.0:
        true_ratio = float("inf") if true_high > 0.0 else 0.0
    else:
        true_ratio = true_high / true_low

    return observed_ratio - true_ratio


def habitat_effect_recovery(estimated_coef: np.ndarray, true_coef: np.ndarray) -> dict[str, float]:
    """Summarize how well estimated habitat-effect coefficients recover truth.

    Parameters
    ----------
    estimated_coef, true_coef:
        Arrays of matching shape (typically one entry per species).

    Returns
    -------
    dict
        ``bias`` (eq. 132): mean signed error, ``estimated - true``.
        ``rmse`` (eq. 133): root-mean-square error.
        ``sign_recovery_rate`` (eq. 134): fraction of entries where
        ``sign(estimated) == sign(true)``.
    """
    estimated_coef = np.asarray(estimated_coef, dtype=float)
    true_coef = np.asarray(true_coef, dtype=float)
    if estimated_coef.shape != true_coef.shape:
        raise ValueError(
            f"shape mismatch: estimated_coef {estimated_coef.shape} vs true_coef {true_coef.shape}"
        )
    diff = estimated_coef - true_coef
    bias = float(np.mean(diff))
    rmse = float(np.sqrt(np.mean(diff**2)))
    sign_recovery_rate = float(np.mean(np.sign(estimated_coef) == np.sign(true_coef)))
    return {"bias": bias, "rmse": rmse, "sign_recovery_rate": sign_recovery_rate}


def occupancy_map_rmse(
    estimated_intercept: np.ndarray,
    estimated_habitat_coef: np.ndarray,
    true_intercept: np.ndarray,
    true_habitat_coef: np.ndarray,
    landscape_covariate: np.ndarray,
) -> float:
    """Landscape-scale occupancy-prediction error (breadth-rewarding).

    For each guild, evaluates the *fitted* occupancy-habitat model
    ``psi_hat(x) = sigmoid(intercept_hat + coef_hat * x)`` and the true model
    ``psi_true(x) = sigmoid(intercept_true + coef_true * x)`` over the whole
    landscape's habitat-covariate distribution ``x`` (``landscape_covariate``,
    e.g. every grid cell's canopy cover -- *not* only visited sites), and
    returns the RMSE of ``psi_hat - psi_true`` pooled over guilds and cells.

    Unlike :func:`occupancy_rmse` (evaluated at visited sites, and thus
    rewarding sampling *depth*), this rewards estimating the habitat-occupancy
    relationship across the full covariate *range* -- i.e. sampling *breadth*.
    A platform that samples only a narrow covariate band fits a poorly
    constrained slope that extrapolates badly across the landscape and scores
    worse, even if it fit its own visited sites well.

    Guilds whose fitted parameters are non-finite (never detected -> no fit)
    are excluded via ``nanmean``; if no guild is fittable, or the landscape
    covariate is empty, returns ``nan``.
    """
    x = np.asarray(landscape_covariate, dtype=float).ravel()
    if x.size == 0:
        return float("nan")
    ei = np.asarray(estimated_intercept, dtype=float)[:, None]
    ec = np.asarray(estimated_habitat_coef, dtype=float)[:, None]
    ti = np.asarray(true_intercept, dtype=float)[:, None]
    tc = np.asarray(true_habitat_coef, dtype=float)[:, None]
    xr = x[None, :]

    def _sig(a: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(a, -50.0, 50.0)))

    sq_err = (_sig(ei + ec * xr) - _sig(ti + tc * xr)) ** 2  # (S, X)
    if not np.any(np.isfinite(sq_err)):
        return float("nan")
    return float(np.sqrt(np.nanmean(sq_err)))


def compute_ecological_metrics(
    history: DetectionHistory,
    psi_hat_sj: np.ndarray,
    psi_true_sj: np.ndarray,
    estimated_habitat_coef: np.ndarray,
    true_habitat_coef: np.ndarray,
    rare_mask: np.ndarray,
    split_m: float = 10.0,
    *,
    estimated_intercept: np.ndarray | None = None,
    true_intercept: np.ndarray | None = None,
    landscape_covariate: np.ndarray | None = None,
) -> dict[str, float]:
    """Convenience aggregator computing all ecological metrics at once.

    Parameters
    ----------
    history:
        The detection history (supplies ``y``, ``z_true``, and
        ``guild_vertical_mean_m``).
    psi_hat_sj, psi_true_sj:
        Estimated and true per-species-per-site occupancy probability,
        shape ``(S, J)``.
    estimated_habitat_coef, true_habitat_coef:
        Estimated and true per-species habitat-logit coefficients.
    rare_mask:
        Boolean array, shape ``(S,)``, flagging rare species.
    split_m:
        Height threshold for the vertical-guild metrics.

    Returns
    -------
    dict[str, float]
    """
    habitat_recovery = habitat_effect_recovery(estimated_habitat_coef, true_habitat_coef)
    return {
        "observed_richness": float(observed_richness(history.y)),
        "true_richness": float(true_richness(history.z_true)),
        "richness_recall": richness_recall(history.y, history.z_true),
        "occupancy_rmse": occupancy_rmse(psi_hat_sj, psi_true_sj),
        "rare_species_detection_probability": rare_species_detection_probability(
            history.y, rare_mask
        ),
        "false_absence_rate": false_absence_rate(history.y, history.z_true),
        "canopy_ground_detection_ratio": canopy_ground_detection_ratio(
            history.y, history.guild_vertical_mean_m, split_m
        ),
        "vertical_guild_bias": vertical_guild_bias(
            history.y, history.z_true, history.guild_vertical_mean_m, split_m
        ),
        "habitat_effect_bias": habitat_recovery["bias"],
        "habitat_effect_sign_recovery": habitat_recovery["sign_recovery_rate"],
        "occupancy_map_rmse": (
            occupancy_map_rmse(
                estimated_intercept,
                estimated_habitat_coef,
                true_intercept,
                true_habitat_coef,
                landscape_covariate,
            )
            if estimated_intercept is not None
            and true_intercept is not None
            and landscape_covariate is not None
            else float("nan")
        ),
    }


__all__ = [
    "canopy_ground_detection_ratio",
    "compute_ecological_metrics",
    "false_absence_rate",
    "habitat_effect_recovery",
    "occupancy_map_rmse",
    "occupancy_rmse",
    "rare_species_detection_probability",
    "vertical_guild_bias",
]

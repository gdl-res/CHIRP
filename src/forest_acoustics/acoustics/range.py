"""Conservative maximum detection range, used to prune implausible pairs.

The corrected observation model evaluates every call against every *plausible*
active receiver. "Plausible" needs a definition, and an honest one has to admit
a limitation: :func:`~forest_acoustics.acoustics.detection.detection_probability`
is a logistic, so it is strictly positive at every SNR, and
:func:`~forest_acoustics.acoustics.propagation.received_level_db` adds an
unbounded Gaussian. **No finite radius makes detection exactly impossible.**

So the prune is sound only up to a declared epsilon, and that epsilon is a
documented model parameter rather than a hidden optimization constant:

- ``acoustics.detection_prune_p_epsilon`` -- the per-pair detection probability
  below which a pair may be discarded. ``0.0`` (the default) disables pruning
  entirely, in which case the model is exact.
- ``acoustics.detection_prune_n_sigma`` -- how many standard deviations of
  favourable source-level and propagation noise to assume when bounding the
  range.
- ``acoustics.max_detection_range_m`` -- a hard override.

Every assumption used to compute the bound is deliberately optimistic (the
loudest guild, the quietest noise floor, the best sensor, no vegetation on the
path), so the returned radius over-estimates the true detectable range and the
prune cannot remove a pair that the unpruned model would plausibly have
detected. Because per-pair draws are counter-based
(:class:`~forest_acoustics.simulation.pair_rng.PairRandom`), the surviving pairs
are additionally *bit-identical* to their unpruned counterparts.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .propagation import atmospheric_loss_db, spreading_loss_db

if TYPE_CHECKING:
    from forest_acoustics.config.models import AcousticsCfg, SensorCfg, SpeciesConfig

__all__ = ["conservative_max_range_m", "required_snr_db"]

#: Upper bound for the bisection search (m). Far beyond any plausible forest
#: detection distance; only reached when losses are configured to near zero.
_MAX_SEARCH_RADIUS_M = 1.0e6

#: Bisection tolerance (m). Well below the support pitch, so the bound's
#: precision never determines which cells pair.
_TOLERANCE_M = 0.5


def required_snr_db(acoustics: AcousticsCfg, p_epsilon: float) -> float:
    """SNR at which detection probability equals ``p_epsilon``.

    Inverts ``p = sigmoid(beta0 + beta1 * snr)``. Returns ``-inf`` when
    ``beta1 <= 0`` (detection does not improve with SNR, so no range bound can
    be justified).
    """
    if acoustics.detection_beta1 <= 0.0:
        return float("-inf")
    p = min(max(p_epsilon, 1e-15), 1.0 - 1e-15)
    logit = math.log(p / (1.0 - p))
    return float((logit - acoustics.detection_beta0) / acoustics.detection_beta1)


def _best_case_source_level_db(species: SpeciesConfig, n_sigma: float) -> float:
    """Loudest plausible call in the community."""
    return max(
        float(g.source.level_db_mean + n_sigma * g.source.level_db_sd) for g in species.guilds
    )


def _best_case_gain_db(sensors: list[SensorCfg], extra_gain_db: float) -> float:
    """Largest SNR bonus any receiver can contribute."""
    from forest_acoustics.sensors.microphone import array_gain_db

    if not sensors:
        return extra_gain_db
    return max(array_gain_db(s) for s in sensors) + extra_gain_db


def _quietest_noise_db(sensors: list[SensorCfg], min_ambient_db: float) -> float:
    """Lowest noise floor any receiver can experience.

    Power-combining can only raise a level, so the quietest possible floor is
    the combination of the minimum ambient level with the quietest sensor.
    """
    from forest_acoustics.acoustics.masking import combine_levels_db

    if not sensors:
        return min_ambient_db
    quietest_sensor = min(float(s.self_noise_db) for s in sensors)
    return float(combine_levels_db(min_ambient_db, quietest_sensor))


def conservative_max_range_m(
    species: SpeciesConfig,
    sensors: list[SensorCfg],
    acoustics: AcousticsCfg,
    *,
    min_ambient_db: float,
    extra_gain_db: float = 0.0,
) -> float:
    """Radius beyond which no pair can reach ``detection_prune_p_epsilon``.

    Returns ``inf`` when pruning is disabled, when the configuration admits no
    sound bound (``detection_beta1 <= 0``), or when the propagation model has
    no distance-dependent loss at all.

    Args:
        species: the community, for the loudest source level.
        sensors: every sensor any receiver may use.
        acoustics: propagation and detection parameters.
        min_ambient_db: the lowest ambient level reachable in this scenario.
        extra_gain_db: the largest continuous payload SNR bonus (e.g. a UGV's).
    """
    if acoustics.max_detection_range_m is not None:
        return float(acoustics.max_detection_range_m)

    p_epsilon = float(acoustics.detection_prune_p_epsilon)
    if p_epsilon <= 0.0:
        return float("inf")

    snr_min = required_snr_db(acoustics, p_epsilon)
    if not math.isfinite(snr_min):
        return float("inf")

    n_sigma = float(acoustics.detection_prune_n_sigma)
    level_db = _best_case_source_level_db(species, n_sigma)
    level_db += _best_case_gain_db(sensors, extra_gain_db)
    level_db += n_sigma * float(acoustics.stochastic_sd_db)

    noise_db = _quietest_noise_db(sensors, min_ambient_db)
    budget_db = level_db - noise_db - snr_min
    if budget_db <= 0.0:
        return 0.0

    def loss_db(r_m: float) -> float:
        """Minimum plausible path loss at range ``r_m``.

        Vegetation loss is omitted (``canopy_cover = 0``) because a clear path
        is always possible somewhere in the landscape, and omitting it can only
        widen the bound.
        """
        r = np.asarray([max(r_m, 0.0)], dtype=np.float64)
        spreading = float(spreading_loss_db(r, exponent_db=acoustics.spreading_exponent_db)[0])
        atmospheric = float(atmospheric_loss_db(r, acoustics.air_absorption_db_per_m)[0])
        return spreading + atmospheric

    if loss_db(_MAX_SEARCH_RADIUS_M) <= budget_db:
        # Losses too weak to ever exhaust the budget: no sound finite bound.
        return float("inf")

    low, high = 0.0, _MAX_SEARCH_RADIUS_M
    while high - low > _TOLERANCE_M:
        mid = 0.5 * (low + high)
        if loss_db(mid) <= budget_db:
            low = mid
        else:
            high = mid
    return float(high)

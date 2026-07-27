"""Site-level Bernoulli occupancy (CLAUDE.md Sec. "Occupancy and abundance").

This is the Milestone-2 minimum-viable occupancy model: one static,
covariate-dependent occupancy probability per guild, realized as an
independent Bernoulli draw at each site. Sites are supplied by the caller
(e.g. a :class:`~forest_acoustics.simulation.records.StationLayout`) -- this
module never places sites itself.

``logit(psi) = intercept_logit + habitat_coef * habitat_covariate``
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forest_acoustics.config import GuildCfg, SpeciesConfig

__all__ = ["assign_occupancy", "occupancy_probability"]


def occupancy_probability(guild: GuildCfg, habitat_covariate: ArrayLike) -> NDArray[np.float64]:
    """Per-site occupancy probability ``psi`` for one guild.

    Vectorized over sites: ``habitat_covariate`` may be a scalar or a 1-D
    array of per-site covariate values.

    Args:
        guild: the guild's configuration (uses ``guild.occupancy``).
        habitat_covariate: per-site habitat covariate value(s).

    Returns:
        ``psi = sigmoid(intercept_logit + habitat_coef * habitat_covariate)``,
        an array in ``(0, 1)`` with the broadcast shape of
        ``habitat_covariate``.
    """
    covariate = np.asarray(habitat_covariate, dtype=np.float64)
    logit_psi = guild.occupancy.intercept_logit + guild.occupancy.habitat_coef * covariate
    return 1.0 / (1.0 + np.exp(-logit_psi))


def assign_occupancy(
    species: SpeciesConfig,
    habitat_covariate: ArrayLike,
    gen: np.random.Generator,
) -> NDArray[np.bool_]:
    """Draw a realized occupancy state ``Z`` for every (guild, site) pair.

    Args:
        species: the community of guilds (``species.guilds``, length ``S``).
        habitat_covariate: per-site habitat covariate, shape ``(J,)``.
        gen: an injected, dependency-provided random generator (e.g.
            ``SeedManager.generator("occurrence")``). Never the numpy global
            RNG.

    Returns:
        Boolean array ``Z`` of shape ``(S, J)``: ``Z[s, j]`` is ``True`` iff
        guild ``s`` is occupied at site ``j``. Deterministic given ``gen``'s
        state (i.e. reproducible across two generators seeded identically).
    """
    covariate = np.asarray(habitat_covariate, dtype=np.float64)
    n_sites = covariate.shape[0]
    n_guilds = len(species.guilds)

    z = np.empty((n_guilds, n_sites), dtype=np.bool_)
    for s, guild in enumerate(species.guilds):
        psi = occupancy_probability(guild, covariate)
        draws = gen.random(n_sites)
        z[s, :] = draws < psi
    return z

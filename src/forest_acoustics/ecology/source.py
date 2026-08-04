"""Per-caller source placement (CLAUDE.md "Ecological state" / Sec. 23.2).

MVP simplification (explicit assumption, CLAUDE.md "Transparent
assumptions"): every occupied (guild, site) pair is realized as exactly
*one* caller/territory ("abundance == 1 given occupancy"). Multi-individual
abundance (Poisson/negative-binomial counts per occupied site) is a later
extension noted in CLAUDE.md's "Occupancy and abundance" section and is not
implemented here; :func:`place_sources` documents this so it is not a hidden
correction factor.

Each caller's horizontal position is the station/site location plus a
uniform random offset within :data:`HOME_RANGE_RADIUS_M` (a placeholder
"home range" -- CLAUDE.md's ecological-state model calls out horizontal
location and optional movement as extensible; a fixed-radius uniform-disk
offset is the simplest non-degenerate choice and is named/documented here so
it can be replaced by a real home-range/territory model later without
changing the public interface).
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.config import SpeciesConfig
from forest_acoustics.environment import Environment
from forest_acoustics.simulation.records import SiteSupport, SourcePopulation

from .vertical_distribution import sample_source_height

__all__ = ["HOME_RANGE_RADIUS_M", "place_sources"]

#: MVP horizontal home-range radius (meters) around a site within which an
#: occupying caller is placed. Uniform over the disk of this radius, clipped
#: to stay within the environment grid. See module docstring for the
#: intended later extension to a real home-range/territory model.
HOME_RANGE_RADIUS_M: float = 30.0

#: Fraction of a grid cell subtracted from the upper clip bound so a placed
#: source position always satisfies `Grid.in_bounds` (which excludes the
#: exact far edge) rather than landing exactly on `width_m`/`height_m`.
_BOUNDARY_EPSILON_M = 1e-6


def place_sources(
    species: SpeciesConfig,
    layout: SiteSupport,
    Z: np.ndarray,
    env: Environment,
    gen: np.random.Generator,
) -> SourcePopulation:
    """Place one caller for every occupied (guild, site) pair.

    For each ``(s, j)`` with ``Z[s, j]`` True: draws a horizontal offset
    uniform over the disk of radius :data:`HOME_RANGE_RADIUS_M` around site
    ``j``'s ``(x_m, y_m)``, clips the resulting position to the environment
    grid bounds, then samples a height above local ground (constrained to
    the local canopy at that clipped position) via
    :func:`~forest_acoustics.ecology.vertical_distribution.sample_source_height`.

    ``z_m`` is height above local ground (matching the
    :class:`SourcePopulation`/:class:`CallSet` field convention and the
    already-ground-relative `Environment.canopy_height_m` convention); no
    `ground_elevation_m` offset is added, so this position composes directly
    with downstream code that queries canopy/ground fields at
    ``(x_m, y_m)``.

    Args:
        species: the community of guilds; ``species.guilds`` order defines
            ``species_index``/``species_ids`` in the returned population.
        layout: the indexed sites callers are placed around -- a
            :class:`~forest_acoustics.simulation.records.StationLayout` on the
            legacy path, an
            :class:`~forest_acoustics.simulation.records.EcologicalSupport` on
            the corrected path. ``Z``'s second axis indexes into its arrays in
            order.
        Z: occupancy realization, shape ``(S, J)`` bool, e.g. from
            :func:`forest_acoustics.ecology.occupancy.assign_occupancy`.
        env: the scenario environment, queried for local canopy height and
            grid bounds.
        gen: an injected random generator (e.g.
            ``SeedManager.generator("occurrence")``). Never the numpy global
            RNG.

    Returns:
        A :class:`SourcePopulation` with exactly one row per True entry of
        ``Z``, in guild-then-site order.
    """
    species_ids = [g.id for g in species.guilds]
    n_guilds, n_sites = Z.shape
    if n_sites != layout.n_sites:
        raise ValueError(
            f"Z has {n_sites} sites but layout has {layout.n_sites} sites; shapes must match"
        )

    species_index_parts: list[np.ndarray] = []
    source_id_parts: list[np.ndarray] = []
    site_id_parts: list[np.ndarray] = []
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []

    next_source_id = 0
    max_x = env.grid.width_m - _BOUNDARY_EPSILON_M
    max_y = env.grid.height_m - _BOUNDARY_EPSILON_M

    for s in range(n_guilds):
        occupied = np.nonzero(Z[s])[0]
        n_occ = occupied.shape[0]
        if n_occ == 0:
            continue
        guild = species.guilds[s]

        site_x = layout.x_m[occupied]
        site_y = layout.y_m[occupied]

        radius = HOME_RANGE_RADIUS_M * np.sqrt(gen.random(n_occ))
        angle = gen.random(n_occ) * 2.0 * np.pi
        x = np.clip(site_x + radius * np.cos(angle), 0.0, max_x)
        y = np.clip(site_y + radius * np.sin(angle), 0.0, max_y)

        canopy_here = env.canopy_height_m_at(x, y)
        z = sample_source_height(guild.vertical, canopy_here, gen)

        ids = next_source_id + np.arange(n_occ, dtype=np.int64)
        next_source_id += n_occ

        species_index_parts.append(np.full(n_occ, s, dtype=np.int64))
        source_id_parts.append(ids)
        site_id_parts.append(layout.site_id[occupied])
        x_parts.append(x)
        y_parts.append(y)
        z_parts.append(z)

    if not species_index_parts:
        empty_int = np.empty(0, dtype=np.int64)
        empty_float = np.empty(0, dtype=np.float64)
        return SourcePopulation(
            species_index=empty_int,
            source_id=empty_int.copy(),
            site_id=empty_int.copy(),
            x_m=empty_float,
            y_m=empty_float.copy(),
            z_m=empty_float.copy(),
            species_ids=species_ids,
        )

    return SourcePopulation(
        species_index=np.concatenate(species_index_parts),
        source_id=np.concatenate(source_id_parts),
        site_id=np.concatenate(site_id_parts),
        x_m=np.concatenate(x_parts),
        y_m=np.concatenate(y_parts),
        z_m=np.concatenate(z_parts),
        species_ids=species_ids,
    )

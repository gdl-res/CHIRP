"""Greedy nearest-neighbor coverage route policy (baseline 2 in ``CLAUDE.md``
Sec. "Routing and scheduling policies": nearest unvisited or
coverage-oriented routing).

A single greedy-nearest-neighbor implementation serves both the "nearest
unvisited" and "coverage-oriented" baselines named in ``CLAUDE.md``: starting
from the candidate closest to the launch/base point and then repeatedly
stepping to the nearest not-yet-visited candidate produces a short,
coverage-oriented tour without requiring a full TSP solver. ``NearestPolicy``
is exported as an alias for the same class rather than a distinct
current-position variant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forest_acoustics.routing.base import RouteCosts
from forest_acoustics.routing.graph import euclidean_distance_matrix

__all__ = ["CoveragePolicy", "NearestPolicy"]


@dataclass
class CoveragePolicy:
    """Deterministic greedy nearest-neighbor tour over candidate waypoints.

    Starts at the candidate nearest to the base/launch point, then
    repeatedly visits the nearest not-yet-visited candidate until all
    candidates are ordered. Ties (equal-distance candidates) are broken by
    lowest index, unless ``gen`` is used to shuffle tied candidates before
    selection -- ``gen`` is otherwise unused, so results are deterministic
    for a given set of coordinates.
    """

    def order(
        self,
        x_m: np.ndarray,
        y_m: np.ndarray,
        base_x_m: float,
        base_y_m: float,
        gen: np.random.Generator,
        costs: RouteCosts | None = None,
    ) -> np.ndarray:
        """Return a greedy nearest-neighbor visiting order.

        Parameters mirror :class:`~forest_acoustics.routing.base.RoutePolicy`.
        ``gen`` is accepted for interface compatibility but is not used to
        perturb the deterministic tie-breaking rule (lowest index first).

        When ``costs`` is supplied the tour is greedy over *those* costs rather
        than straight-line distance -- the difference between a UGV routing
        around a ravine and one pretending it can drive through it.
        """
        x_m = np.asarray(x_m, dtype=float)
        y_m = np.asarray(y_m, dtype=float)
        n = len(x_m)
        if n == 0:
            return np.array([], dtype=int)

        if costs is not None:
            dist = np.asarray(costs.site_to_site, dtype=float)
            dist_from_base = np.asarray(costs.base_to_site, dtype=float)
        else:
            dist = euclidean_distance_matrix(x_m, y_m)
            dx0 = x_m - base_x_m
            dy0 = y_m - base_y_m
            dist_from_base = np.sqrt(dx0 * dx0 + dy0 * dy0)

        visited = np.zeros(n, dtype=bool)
        order = np.empty(n, dtype=int)

        current = int(np.argmin(dist_from_base))
        order[0] = current
        visited[current] = True

        for step in range(1, n):
            row = dist[current].copy()
            row[visited] = np.inf
            nxt = int(np.argmin(row))
            order[step] = nxt
            visited[nxt] = True
            current = nxt

        return order


NearestPolicy = CoveragePolicy

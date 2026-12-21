"""Habitat-stratified route policy (baseline "habitat-stratified routing" in
``CLAUDE.md`` Sec. "Routing and scheduling policies").

Interleaving rule
------------------
Candidates are first grouped by their integer ``strata`` label (e.g. a
habitat class supplied by the caller). Within each stratum the candidates
are ordered by a greedy nearest-neighbor chain (starting from the
within-stratum candidate nearest the base), exactly as in
:class:`~forest_acoustics.routing.coverage_policy.CoveragePolicy` but
restricted to that stratum's members. The final visiting order is then a
round-robin interleave across strata (sorted by ascending stratum label):
one waypoint from stratum 0, one from stratum 1, ..., one from stratum
``K - 1``, then back to stratum 0, and so on, skipping any stratum that has
already been exhausted. This spreads the visiting order across strata
instead of finishing one habitat class before moving to the next.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from forest_acoustics.routing.base import RouteCosts
from forest_acoustics.routing.graph import euclidean_distance_matrix

__all__ = ["StratifiedPolicy"]


def _within_stratum_order(
    indices: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    base_x_m: float,
    base_y_m: float,
) -> np.ndarray:
    """Greedy nearest-neighbor order restricted to ``indices``.

    Returns the members of ``indices`` reordered into a nearest-neighbor
    chain, starting from the member nearest to the base point.
    """
    m = len(indices)
    if m == 0:
        return indices
    sub_x = x_m[indices]
    sub_y = y_m[indices]
    dist = euclidean_distance_matrix(sub_x, sub_y)
    dx0 = sub_x - base_x_m
    dy0 = sub_y - base_y_m
    dist_from_base = np.sqrt(dx0 * dx0 + dy0 * dy0)

    visited = np.zeros(m, dtype=bool)
    local_order = np.empty(m, dtype=int)
    current = int(np.argmin(dist_from_base))
    local_order[0] = current
    visited[current] = True
    for step in range(1, m):
        row = dist[current].copy()
        row[visited] = np.inf
        nxt = int(np.argmin(row))
        local_order[step] = nxt
        visited[nxt] = True
        current = nxt
    return indices[local_order]


@dataclass
class StratifiedPolicy:
    """Round-robin interleave of a greedy nearest-neighbor order per stratum.

    Attributes
    ----------
    strata_fn:
        Callable mapping the ``(x_m, y_m)`` handed to :meth:`order` to one
        integer stratum label each. Preferred over ``strata``: the labels are
        derived from the coordinates actually being routed, so they cannot
        fall out of alignment with them.

        This matters because a caller does not generally know, at construction
        time, which sites :meth:`order` will receive. A UGV routes its
        *remaining reachable* candidates -- a strictly smaller set on every
        sortie after the first, and smaller than the layout even on the first
        whenever the traversability graph excludes a candidate. A label array
        built against the full layout is wrong for all of those calls.
    strata:
        Integer stratum label for each candidate waypoint, shape ``(N,)``,
        aligned with the ``x_m``/``y_m`` later passed to :meth:`order`. An
        explicit alignment assertion by the caller: a mismatch raises rather
        than silently mislabelling.

    If both are ``None`` no strata information is available and :meth:`order`
    falls back to a uniformly random order -- which makes the policy
    indistinguishable from ``route_policy: random``, so callers that mean to
    stratify must supply one of them.
    """

    strata: np.ndarray | None = field(default=None)
    strata_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = field(default=None)

    def _labels(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray | None:
        """Stratum label per candidate, or ``None`` for the random fallback."""
        n = len(x_m)
        if self.strata_fn is not None:
            labels = np.asarray(self.strata_fn(x_m, y_m))
            if labels.shape != (n,):
                raise ValueError(
                    f"strata_fn returned shape {labels.shape}, expected ({n},); "
                    "it must label exactly the coordinates it is given"
                )
            return labels
        if self.strata is None:
            return None
        labels = np.asarray(self.strata)
        if labels.shape != (n,):
            raise ValueError("strata must have shape (len(x_m),)")
        return labels

    def order(
        self,
        x_m: np.ndarray,
        y_m: np.ndarray,
        base_x_m: float,
        base_y_m: float,
        gen: np.random.Generator,
        costs: RouteCosts | None = None,
    ) -> np.ndarray:
        """Return a strata-interleaved visiting order.

        Strata are resolved against the coordinates passed here -- see
        :attr:`strata_fn`. Falls back to
        :meth:`numpy.random.Generator.permutation` when neither
        :attr:`strata_fn` nor :attr:`strata` is set. ``costs`` is ignored: the
        interleaving is driven by stratum membership, and the within-stratum
        ordering is a coordinate sweep rather than a cost-minimizing tour.

        Note that when a mission routes its candidates over several sorties,
        each call sees only that sortie's remaining sites, so the interleave is
        balanced within a sortie rather than globally across the whole layout.
        """
        del costs
        x_m = np.asarray(x_m, dtype=float)
        y_m = np.asarray(y_m, dtype=float)
        n = len(x_m)
        if n == 0:
            return np.array([], dtype=int)

        strata = self._labels(x_m, y_m)
        if strata is None:
            return gen.permutation(n)

        labels = np.unique(strata)
        per_stratum_order = [
            _within_stratum_order(np.flatnonzero(strata == label), x_m, y_m, base_x_m, base_y_m)
            for label in labels
        ]

        order = np.empty(n, dtype=int)
        cursor = 0
        positions = [0] * len(labels)
        remaining = n
        while remaining > 0:
            for i in range(len(labels)):
                pos = positions[i]
                group = per_stratum_order[i]
                if pos < len(group):
                    order[cursor] = group[pos]
                    positions[i] += 1
                    cursor += 1
                    remaining -= 1
        return order

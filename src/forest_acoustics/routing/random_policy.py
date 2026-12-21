"""Random-order route policy (baseline 1 in ``CLAUDE.md`` Sec. "Routing and
scheduling policies": random feasible site selection).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forest_acoustics.routing.base import RouteCosts

__all__ = ["RandomRoutePolicy"]


@dataclass
class RandomRoutePolicy:
    """Visit candidate waypoints in a uniformly random order.

    The order is drawn from the injected generator via
    :meth:`numpy.random.Generator.permutation`, so it is reproducible for a
    fixed generator state and independent across distinct seeds.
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
        """Return a uniformly random permutation of ``range(len(x_m))``.

        ``costs`` is ignored: a random order does not consult distance at all,
        so it is identical on Euclidean and graph costs.
        """
        del costs
        n = len(np.asarray(x_m))
        return gen.permutation(n)

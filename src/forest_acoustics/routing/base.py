"""Common route-policy interface (math-model PDF Sec. 14: survey routes).

A route policy takes a set of candidate waypoints (given as coordinate
arrays) plus a base/launch point and returns the ORDER in which those
waypoints should be visited -- a permutation of their indices. Policies do
not decide *how many* waypoints get visited: endurance/energy truncation of
the ordered route is the consuming platform's responsibility (the UAV in
Milestone 3, the UGV in Milestone 4), applied after a policy has produced an
order.

Concrete policies:

- :class:`~forest_acoustics.routing.random_policy.RandomRoutePolicy`
- :class:`~forest_acoustics.routing.coverage_policy.CoveragePolicy`
- :class:`~forest_acoustics.routing.stratified_policy.StratifiedPolicy`
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

__all__ = ["RoutePolicy"]


@runtime_checkable
class RoutePolicy(Protocol):
    """Protocol satisfied by every waypoint-ordering policy.

    Implementations must be pure functions of their inputs (plus the
    injected random generator): the same coordinates, base position, and
    generator state must always produce the same order.
    """

    def order(
        self,
        x_m: np.ndarray,
        y_m: np.ndarray,
        base_x_m: float,
        base_y_m: float,
        gen: np.random.Generator,
    ) -> np.ndarray:
        """Return a visiting order for the given candidate waypoints.

        Parameters
        ----------
        x_m, y_m:
            Candidate-waypoint coordinate arrays of shape ``(N,)``, in
            meters.
        base_x_m, base_y_m:
            Launch/base position, in meters.
        gen:
            Dependency-injected random number generator. Deterministic
            policies may ignore it except for tie-breaking.

        Returns
        -------
        Integer array of shape ``(N,)``: a permutation of
        ``range(N)`` giving the visiting sequence (index of the first
        waypoint visited, then the second, ...).
        """
        ...

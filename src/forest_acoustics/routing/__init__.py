"""Routing graph construction and site-selection/scheduling policies.

Implements the waypoint-ORDERING policies described in the math-model PDF
Sec. 14 (survey routes) and ``CLAUDE.md`` Sec. "Routing and scheduling
policies". A policy consumes candidate waypoint coordinates plus a base
point and returns a visiting order (a permutation of candidate indices);
endurance/return-to-base truncation of that order is left to the consuming
platform (UAV in Milestone 3, UGV in Milestone 4).
"""

from __future__ import annotations

from typing import Any

from forest_acoustics.routing.base import RouteCosts, RoutePolicy
from forest_acoustics.routing.coverage_policy import CoveragePolicy, NearestPolicy
from forest_acoustics.routing.graph import euclidean_distance_matrix, route_length_m
from forest_acoustics.routing.random_policy import RandomRoutePolicy
from forest_acoustics.routing.stratified_policy import StratifiedPolicy

__all__ = [
    "RouteCosts",
    "RoutePolicy",
    "RandomRoutePolicy",
    "CoveragePolicy",
    "NearestPolicy",
    "StratifiedPolicy",
    "euclidean_distance_matrix",
    "route_length_m",
    "make_policy",
]


def make_policy(name: str, **kwargs: Any) -> RoutePolicy:
    """Construct a :class:`RoutePolicy` by name.

    Parameters
    ----------
    name:
        One of ``"random"``, ``"coverage"``, ``"nearest"`` (alias for
        ``"coverage"``), or ``"stratified"``.
    **kwargs:
        Forwarded to the policy's constructor (e.g. ``strata=`` for
        ``"stratified"``).

    Raises
    ------
    ValueError
        If ``name`` is not a recognized policy name.
    """
    factories: dict[str, type[RoutePolicy]] = {
        "random": RandomRoutePolicy,
        "coverage": CoveragePolicy,
        "nearest": NearestPolicy,
        "stratified": StratifiedPolicy,
    }
    try:
        factory = factories[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown route policy name {name!r}; expected one of {sorted(factories)}"
        ) from exc
    return factory(**kwargs)

"""Pairwise-distance and route-length helpers for waypoint routing.

These are pure geometric utilities on flat ``(x_m, y_m)`` coordinate arrays.
They intentionally know nothing about terrain traversability, obstacles, or
graph-based (non-Euclidean) travel cost -- that is reserved for the UGV
traversability graph described in ``CLAUDE.md`` (Milestone 4). For
Milestone 3 (UAV) straight-line Euclidean distance is the correct transit
model, and route-ordering policies in this package only need relative
distances, not real terrain cost, to decide a visiting order.
"""

from __future__ import annotations

import numpy as np

__all__ = ["euclidean_distance_matrix", "route_length_m"]


def euclidean_distance_matrix(x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances between ``N`` points, in meters.

    Parameters
    ----------
    x_m, y_m:
        Coordinate arrays of shape ``(N,)``, in meters.

    Returns
    -------
    Distance matrix of shape ``(N, N)``, symmetric with a zero diagonal.
    """
    x_m = np.asarray(x_m, dtype=float)
    y_m = np.asarray(y_m, dtype=float)
    if x_m.shape != y_m.shape:
        raise ValueError("x_m and y_m must have the same shape")
    dx = x_m[:, None] - x_m[None, :]
    dy = y_m[:, None] - y_m[None, :]
    return np.sqrt(dx * dx + dy * dy)


def route_length_m(
    order: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    base_x_m: float,
    base_y_m: float,
) -> float:
    """Total path length of ``base -> ordered waypoints -> base``, in meters.

    Parameters
    ----------
    order:
        Integer permutation of ``range(len(x_m))`` giving the visiting
        sequence.
    x_m, y_m:
        Candidate-waypoint coordinate arrays of shape ``(N,)``, in meters.
    base_x_m, base_y_m:
        Launch/base position, in meters.

    Returns
    -------
    Total Euclidean path length, in meters, including the leg from base to
    the first waypoint and the return leg from the last waypoint to base.
    An empty ``order`` gives a length of ``0.0``.
    """
    order = np.asarray(order, dtype=int)
    x_m = np.asarray(x_m, dtype=float)
    y_m = np.asarray(y_m, dtype=float)
    if order.size == 0:
        return 0.0

    xs = np.concatenate(([base_x_m], x_m[order], [base_x_m]))
    ys = np.concatenate(([base_y_m], y_m[order], [base_y_m]))
    dx = np.diff(xs)
    dy = np.diff(ys)
    return float(np.sum(np.sqrt(dx * dx + dy * dy)))

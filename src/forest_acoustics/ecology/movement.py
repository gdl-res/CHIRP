"""First-order animal-movement model: directional source drift over the
calendar window, plus nearest-site call attribution it enables.

Motivation
----------
With stationary sources every call is attributed to its source's fixed home
site, so a platform's ability to *relocate* is invisible: it hears a source
only where that source has always been. Real animals move, and one of the core
reasons to use a mobile platform is to *track a moving/redistributing
population* that a fixed sensor grid loses. This module adds a deliberately
simple movement model, gated by ``community.movement_speed_m_per_day`` (``0`` =
stationary, exact prior behavior):

* :func:`drift_calls` displaces each call's emission position by
  ``speed * emission_time`` along a per-source random heading (clipped to the
  landscape), so calls emitted later in the window come from farther away.
* :func:`nearest_site_ids` re-attributes each (drifted) call to the nearest
  recording site, replacing the home-site attribution. A static station then
  hears a source only while it wanders within range; a mobile platform, whose
  waypoints span the landscape and are visited at different times, can encounter
  sources across the whole area as they move.

This is a first-order directional-drift model (a fixed heading per source, no
home-range restoring force, correlated turns, or habitat selection), documented
as such -- it is the smallest change that makes movement matter for the
platform comparison, not a behavioural-ecology simulation.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from forest_acoustics.simulation.records import CallSet

__all__ = ["drift_calls", "nearest_site_ids"]


def drift_calls(
    calls: CallSet,
    n_sources: int,
    speed_m_per_day: float,
    gen: np.random.Generator,
    width_m: float,
    height_m: float,
) -> CallSet:
    """Return a copy of `calls` with emission positions drifted by movement.

    Each source ``s`` (``0 <= s < n_sources``) is assigned a fixed random
    heading; a call emitted at ``t_s`` seconds is displaced by
    ``(speed_m_per_day / 86400) * t_s`` metres along that heading, clipped to
    ``[0, width_m] x [0, height_m]``. ``speed_m_per_day <= 0`` or an empty
    call set returns `calls` unchanged (identity), preserving prior behavior.
    """
    if speed_m_per_day <= 0.0 or len(calls) == 0:
        return calls
    angles = gen.uniform(0.0, 2.0 * np.pi, size=max(1, n_sources))
    speed_m_per_s = speed_m_per_day / 86400.0
    disp = speed_m_per_s * np.asarray(calls.t_s, dtype=float)
    src = np.asarray(calls.source_id, dtype=np.int64)
    heading = angles[src]
    new_x = np.clip(np.asarray(calls.x_m, dtype=float) + disp * np.cos(heading), 0.0, width_m)
    new_y = np.clip(np.asarray(calls.y_m, dtype=float) + disp * np.sin(heading), 0.0, height_m)
    return dataclasses.replace(calls, x_m=new_x, y_m=new_y)


def nearest_site_ids(
    call_x_m: np.ndarray,
    call_y_m: np.ndarray,
    site_x_m: np.ndarray,
    site_y_m: np.ndarray,
    site_id: np.ndarray,
) -> np.ndarray:
    """Site id of the nearest recording site to each call's (drifted) position.

    Vectorised nearest-neighbour over the (typically small) candidate-site set.
    Returns an ``int64`` array aligned with the calls; an empty site set yields
    an all ``-1`` array (no site to attribute to).
    """
    call_x_m = np.asarray(call_x_m, dtype=float)
    if call_x_m.size == 0:
        return np.empty(0, dtype=np.int64)
    if np.asarray(site_x_m).size == 0:
        return np.full(call_x_m.shape[0], -1, dtype=np.int64)
    sx = np.asarray(site_x_m, dtype=float)[None, :]
    sy = np.asarray(site_y_m, dtype=float)[None, :]
    dx = call_x_m[:, None] - sx
    dy = np.asarray(call_y_m, dtype=float)[:, None] - sy
    nearest = np.argmin(dx * dx + dy * dy, axis=1)
    return np.asarray(site_id, dtype=np.int64)[nearest]

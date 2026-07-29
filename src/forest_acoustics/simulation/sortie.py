"""Repeated-sortie scheduling for mobile-platform surveys.

A mobile platform (UAV or UGV) does not observe the whole calendar survey
window in a single mission: its endurance limits one mission to a bounded
*active span* (transit + recording for one battery cycle), after which it must
return, service (recharge / battery-swap), and re-launch. Over a calendar
window of ``simulation.duration_s`` the platform therefore flies a *sequence*
of sorties, each contributing one sampling occasion at the sites it visits.

This module provides the single pure function both mobile-survey pipelines
(:mod:`forest_acoustics.simulation.uav_survey`,
:mod:`forest_acoustics.simulation.ugv_survey`) use to decide how many sorties
fit in the window, so ``equal_time`` budgets (a shared calendar duration)
deliver comparable *effort* across platforms instead of crediting a single
short mobile pass against a continuously-recording static network.

Design
------
The number of sorties is a deterministic function of the calendar window, the
per-mission active span, and the between-sortie ground turnaround -- it
consumes no random stream, so it does not perturb any survey's RNG contract.
Each sortie occupies ``mission_active_s`` of activity followed by
``turnaround_s`` of servicing; sorties are packed from ``launch_offset_s`` up
to ``window_s``. At least one sortie always runs (a survey with a mission but a
window too short for even one full cycle still performs that one mission), and
the count is capped at ``max_sorties`` for compute/interpretability. A mission
that visited nothing (``mission_active_s <= 0``) yields exactly one (empty)
sortie rather than an unbounded number of zero-length cycles.
"""

from __future__ import annotations

__all__ = ["n_sorties_in_window", "sortie_launch_times_s"]


def n_sorties_in_window(
    mission_active_s: float,
    turnaround_s: float,
    window_s: float,
    *,
    launch_offset_s: float = 0.0,
    max_sorties: int = 60,
) -> int:
    """Number of whole sorties that fit in a calendar window.

    Each sortie occupies ``mission_active_s + turnaround_s`` of wall-clock
    time; sorties are packed starting at ``launch_offset_s`` and must complete
    their *active* span (the servicing turnaround of the final sortie may fall
    outside the window). The result is always at least 1 and at most
    ``max_sorties``.

    Args:
        mission_active_s: wall-clock active span of one mission (transit +
            recording for a single battery cycle), seconds. ``<= 0`` (nothing
            visited) forces a single sortie.
        turnaround_s: between-sortie ground turnaround (recharge/battery-swap),
            seconds; must be ``>= 0``.
        window_s: the calendar survey window (``simulation.duration_s``),
            seconds.
        launch_offset_s: time of the first launch within the window (e.g. a
            UAV's dawn-chorus launch offset), seconds.
        max_sorties: hard upper bound on the returned count.

    Returns:
        The sortie count, an ``int`` in ``[1, max_sorties]``.
    """
    if max_sorties < 1:
        raise ValueError(f"max_sorties must be >= 1, got {max_sorties}")
    if mission_active_s <= 0.0:
        return 1
    available_s = window_s - launch_offset_s
    if available_s <= mission_active_s:
        # Not even one full active span fits after the launch offset, but the
        # mission still happens once (a single short mobile pass).
        return 1
    period_s = mission_active_s + max(0.0, turnaround_s)
    if period_s <= 0.0:  # pragma: no cover - guarded by turnaround_s >= 0 above
        return max_sorties
    # k sorties fit iff the k-th sortie's *active* span completes within the
    # window: launch_offset + (k-1)*period + mission_active <= window.
    n = 1 + int((available_s - mission_active_s) // period_s)
    return max(1, min(n, max_sorties))


def sortie_launch_times_s(
    n_sorties: int,
    mission_active_s: float,
    turnaround_s: float,
    *,
    launch_offset_s: float = 0.0,
) -> list[float]:
    """Per-sortie launch times (seconds), evenly spaced by the sortie period.

    Sortie ``k`` (0-indexed) launches at
    ``launch_offset_s + k * (mission_active_s + turnaround_s)``. Used to offset
    each sortie's per-waypoint arrival/recording windows so successive sorties
    sample successive slices of the diel calling cycle.
    """
    period_s = max(0.0, mission_active_s) + max(0.0, turnaround_s)
    return [launch_offset_s + k * period_s for k in range(n_sorties)]

"""Unit tests for the Milestone-3 UAV mission domain-record dataclasses in
`forest_acoustics.simulation.records`.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.simulation.records import MissionLog, Route, Waypoint

# ---------------------------------------------------------------------------
# Waypoint
# ---------------------------------------------------------------------------


def test_waypoint_constructs_hover() -> None:
    wp = Waypoint(site_id=3, x_m=10.0, y_m=20.0, z_m=35.0, mode="hover")
    assert wp.site_id == 3
    assert wp.z_m == 35.0
    assert wp.mode == "hover"


def test_waypoint_constructs_landed() -> None:
    wp = Waypoint(site_id=1, x_m=0.0, y_m=0.0, z_m=1.0, mode="landed")
    assert wp.mode == "landed"


def test_waypoint_invalid_mode_raises() -> None:
    with pytest.raises(ValueError, match="mode"):
        Waypoint(site_id=1, x_m=0.0, y_m=0.0, z_m=1.0, mode="flying")


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


def _make_route(n: int = 4) -> Route:
    return Route(
        site_id=np.arange(n, dtype=np.int64),
        x_m=np.linspace(0.0, 100.0, n),
        y_m=np.linspace(0.0, 200.0, n),
        z_m=np.full(n, 30.0),
        mode=np.array(["hover"] * n, dtype=object),
        base_x_m=0.0,
        base_y_m=0.0,
    )


def test_route_len_and_n_waypoints() -> None:
    route = _make_route(4)
    assert len(route) == 4
    assert route.n_waypoints == 4


def test_route_empty_constructor() -> None:
    route = Route.empty(base_x_m=50.0, base_y_m=60.0)
    assert len(route) == 0
    assert route.n_waypoints == 0
    assert route.base_x_m == 50.0
    assert route.base_y_m == 60.0


def test_route_array_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        Route(
            site_id=np.arange(3, dtype=np.int64),
            x_m=np.zeros(3),
            y_m=np.zeros(2),  # mismatched length
            z_m=np.zeros(3),
            mode=np.array(["hover"] * 3, dtype=object),
            base_x_m=0.0,
            base_y_m=0.0,
        )


# ---------------------------------------------------------------------------
# MissionLog
# ---------------------------------------------------------------------------


def test_mission_log_constructs_with_default_return_events() -> None:
    log = MissionLog(
        distance_m=1200.0,
        flight_time_s=180.0,
        recording_time_s=600.0,
        energy_wh=45.0,
        energy_reserve_wh=40.0,
        returned_to_base=True,
        reserve_violated=False,
        waypoints_planned=12,
        waypoints_visited=10,
    )
    assert log.n_return_events == 1
    assert log.returned_to_base is True
    assert log.reserve_violated is False
    assert log.waypoints_visited <= log.waypoints_planned


def test_mission_log_reserve_violation_fields() -> None:
    log = MissionLog(
        distance_m=5000.0,
        flight_time_s=900.0,
        recording_time_s=0.0,
        energy_wh=200.0,
        energy_reserve_wh=0.0,
        returned_to_base=False,
        reserve_violated=True,
        waypoints_planned=12,
        waypoints_visited=2,
        n_return_events=0,
    )
    assert log.reserve_violated is True
    assert log.returned_to_base is False
    assert log.n_return_events == 0

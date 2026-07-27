"""Unit tests for the Milestone-4 `UGVMissionLog` record.

`UGVMissionLog` is a distinct, superset record from the Milestone-3
`MissionLog` (which remains the UAV contract); these tests only cover the
new dataclass's construction and field access.
"""

from __future__ import annotations

from forest_acoustics.simulation import UGVMissionLog
from forest_acoustics.simulation.records import UGVMissionLog as UGVMissionLogFromRecords


def _make_log(**overrides: object) -> UGVMissionLog:
    kwargs: dict[str, object] = {
        "distance_m": 1200.0,
        "travel_time_s": 1200.0,
        "settling_time_s": 240.0,
        "recording_time_s": 3600.0,
        "energy_wh": 45.0,
        "energy_reserve_wh": 300.0,
        "returned_to_base": True,
        "reserve_violated": False,
        "waypoints_planned": 9,
        "waypoints_visited": 8,
        "waypoints_inaccessible": 1,
        "inaccessible_site_ids": [3],
        "effective_speed_ms": 0.9,
        "sensor_quality": 2.5,
    }
    kwargs.update(overrides)
    return UGVMissionLog(**kwargs)  # type: ignore[arg-type]


def test_ugv_mission_log_constructs_with_all_fields() -> None:
    log = _make_log()
    assert log.distance_m == 1200.0
    assert log.travel_time_s == 1200.0
    assert log.settling_time_s == 240.0
    assert log.recording_time_s == 3600.0
    assert log.energy_wh == 45.0
    assert log.energy_reserve_wh == 300.0
    assert log.returned_to_base is True
    assert log.reserve_violated is False
    assert log.waypoints_planned == 9
    assert log.waypoints_visited == 8
    assert log.waypoints_inaccessible == 1
    assert log.inaccessible_site_ids == [3]
    assert log.effective_speed_ms == 0.9
    assert log.sensor_quality == 2.5


def test_ugv_mission_log_inaccessible_site_ids_list_semantics() -> None:
    log = _make_log(waypoints_inaccessible=0, inaccessible_site_ids=[])
    assert log.inaccessible_site_ids == []
    assert isinstance(log.inaccessible_site_ids, list)

    log_multi = _make_log(waypoints_inaccessible=2, inaccessible_site_ids=[3, 7])
    assert log_multi.inaccessible_site_ids == [3, 7]


def test_ugv_mission_log_exported_from_simulation_package() -> None:
    # Accessible both as forest_acoustics.simulation.UGVMissionLog (eager
    # export) and forest_acoustics.simulation.records.UGVMissionLog.
    assert UGVMissionLog is UGVMissionLogFromRecords


def test_ugv_mission_log_reserve_violated_and_not_returned_combination() -> None:
    log = _make_log(returned_to_base=False, reserve_violated=True, energy_reserve_wh=-5.0)
    assert log.returned_to_base is False
    assert log.reserve_violated is True
    assert log.energy_reserve_wh == -5.0

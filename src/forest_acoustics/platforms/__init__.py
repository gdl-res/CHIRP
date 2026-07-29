"""Static, UAV, and UGV platform models, including energy and payload.

Milestone 2 implements the static-station reference platform
(:mod:`.static`) and its shared platform interface (:mod:`.base`).
Milestone 3 implements the UAV platform (:mod:`.uav`, :mod:`.payload`).
Milestone 4 implements the UGV platform (:mod:`.ugv`, with payload/energy
additions in :mod:`.payload`/:mod:`.energy`).

Both :mod:`.uav` and :mod:`.ugv` export a ``plan_mission`` and a
``recording_position`` function with distinct signatures (the UAV's takes a
pre-ordered ``Route`` and a per-waypoint ``mode``; the UGV's takes a
``TraversabilityGraph`` and a candidate ``StationLayout`` and has no
per-waypoint mode). Import the platform-specific module directly
(``from forest_acoustics.platforms import uav`` / ``... import ugv``) when
both are needed in the same scope, since this package's flat namespace can
only re-export one of each name.
"""

from . import ugv as ugv
from .base import Platform, RecordingSchedule
from .budget import apply_budget, apply_sensor_regime, prepare_platform_cfg
from .energy import (
    data_volume_gb,
    match_budget_n_stations,
    recording_energy_wh,
    recording_mode_power_w,
    transit_energy_wh,
    ugv_drive_power_w,
    within_energy_budget,
    within_storage_budget,
)
from .payload import flight_power_w, max_endurance_s, ugv_effective_speed_ms, ugv_sensor_quality_db
from .static import StaticNetwork, build_schedule, place_stations
from .uav import (
    UAVMission,
    is_landing_feasible,
    plan_mission,
    recording_position,
    self_noise_db,
    transit_time_s,
)
from .ugv import UGVBaseUnplaceableError, UGVMission
from .ugv import plan_mission as plan_ugv_mission
from .ugv import recording_position as ugv_recording_position
from .ugv import self_noise_db as ugv_self_noise_db

__all__ = [
    "Platform",
    "RecordingSchedule",
    "StaticNetwork",
    "UAVMission",
    "UGVBaseUnplaceableError",
    "UGVMission",
    "apply_budget",
    "apply_sensor_regime",
    "build_schedule",
    "data_volume_gb",
    "flight_power_w",
    "is_landing_feasible",
    "match_budget_n_stations",
    "max_endurance_s",
    "place_stations",
    "plan_mission",
    "prepare_platform_cfg",
    "plan_ugv_mission",
    "recording_energy_wh",
    "recording_mode_power_w",
    "recording_position",
    "self_noise_db",
    "transit_energy_wh",
    "transit_time_s",
    "ugv",
    "ugv_drive_power_w",
    "ugv_effective_speed_ms",
    "ugv_recording_position",
    "ugv_self_noise_db",
    "ugv_sensor_quality_db",
    "within_energy_budget",
    "within_storage_budget",
]

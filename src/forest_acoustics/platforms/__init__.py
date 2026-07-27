"""Static, UAV, and UGV platform models, including energy and payload.

Milestone 2 implements the static-station reference platform
(:mod:`.static`) and its shared platform interface (:mod:`.base`).
Milestone 3 implements the UAV platform (:mod:`.uav`, :mod:`.payload`).
UGV (Milestone 4) platforms extend :class:`.base.Platform` and are not yet
implemented.
"""

from .base import Platform, RecordingSchedule
from .energy import (
    data_volume_gb,
    match_budget_n_stations,
    recording_energy_wh,
    recording_mode_power_w,
    transit_energy_wh,
    within_energy_budget,
    within_storage_budget,
)
from .payload import flight_power_w, max_endurance_s
from .static import StaticNetwork, build_schedule, place_stations
from .uav import (
    UAVMission,
    is_landing_feasible,
    plan_mission,
    recording_position,
    self_noise_db,
    transit_time_s,
)

__all__ = [
    "Platform",
    "RecordingSchedule",
    "StaticNetwork",
    "UAVMission",
    "build_schedule",
    "data_volume_gb",
    "flight_power_w",
    "is_landing_feasible",
    "match_budget_n_stations",
    "max_endurance_s",
    "place_stations",
    "plan_mission",
    "recording_energy_wh",
    "recording_mode_power_w",
    "recording_position",
    "self_noise_db",
    "transit_energy_wh",
    "transit_time_s",
    "within_energy_budget",
    "within_storage_budget",
]

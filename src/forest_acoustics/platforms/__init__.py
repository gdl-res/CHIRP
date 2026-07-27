"""Static, UAV, and UGV platform models, including energy and payload.

Milestone 2 implements the static-station reference platform
(:mod:`.static`) and its shared platform interface (:mod:`.base`). UAV
(Milestone 3) and UGV (Milestone 4) platforms extend :class:`.base.Platform`
and are not yet implemented.
"""

from .base import Platform, RecordingSchedule
from .energy import (
    data_volume_gb,
    match_budget_n_stations,
    recording_energy_wh,
    within_energy_budget,
    within_storage_budget,
)
from .static import StaticNetwork, build_schedule, place_stations

__all__ = [
    "Platform",
    "RecordingSchedule",
    "StaticNetwork",
    "build_schedule",
    "data_volume_gb",
    "match_budget_n_stations",
    "place_stations",
    "recording_energy_wh",
    "within_energy_budget",
    "within_storage_budget",
]

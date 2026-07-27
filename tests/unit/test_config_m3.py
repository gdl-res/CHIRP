"""Unit tests for the Milestone-3 configuration schema extensions.

Covers the UAV platform configuration (`UAVCfg`), the new numeric
`DisturbanceCfg` fields, and the end-to-end `configs/experiments/m3_uav.yaml`
scenario. Also confirms Milestone-2 configurations still load unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pydantic
import pytest

from forest_acoustics.config import (
    DisturbanceCfg,
    SensorCfg,
    UAVCfg,
    load_config,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UAV_PATH = _REPO_ROOT / "configs" / "platforms" / "uav_default.yaml"
_M3_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m3_uav.yaml"
_M2_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m2_static.yaml"


def _make_sensor() -> SensorCfg:
    return SensorCfg(
        self_noise_db=20.0,
        passband_low_hz=100.0,
        passband_high_hz=15000.0,
        mounting_height_m=1.5,
    )


def _make_uav(**overrides: Any) -> UAVCfg:
    """Construct a `UAVCfg` from minimal valid defaults, with overrides.

    Uses `model_validate` (rather than keyword construction) so that a
    plain `dict[str, Any]` of overrides can be merged in without mypy
    rejecting the loosely-typed `**kwargs` unpacking against `UAVCfg`'s
    precisely-typed `__init__` signature.
    """
    kwargs: dict[str, Any] = {
        "cruise_speed_ms": 10.0,
        "recording_altitude_m": 30.0,
        "battery_wh": 200.0,
        "power_flight_base_w": 150.0,
        "power_hover_w": 180.0,
        "dwell_s": 120.0,
        "self_noise_hover_db": 55.0,
        "self_noise_transit_db": 60.0,
        "self_noise_landed_db": 25.0,
        "n_waypoints": 12,
        "sensor": _make_sensor(),
    }
    kwargs.update(overrides)
    return UAVCfg.model_validate(kwargs)


# ---------------------------------------------------------------------------
# UAVCfg
# ---------------------------------------------------------------------------


def test_uav_cfg_from_yaml_loads_default() -> None:
    uav = UAVCfg.from_yaml(_UAV_PATH)
    assert uav.cruise_speed_ms == 10.0
    assert uav.recording_altitude_m == 15.0
    assert uav.battery_wh == 200.0
    assert uav.reserve_fraction == 0.2
    assert uav.recording_mode == "hover"
    assert uav.route_policy == "coverage"
    assert uav.n_waypoints == 12
    assert uav.dwell_s == 600.0
    assert uav.launch_time_s == 21600.0
    assert uav.base_x_m is None
    assert uav.base_y_m is None
    assert uav.sensor.id == "uav_default"


def test_uav_cfg_constructs_with_defaults() -> None:
    uav = _make_uav()
    assert uav.payload_mass_kg == 0.5
    assert uav.power_flight_payload_w_per_kg == 0.0
    assert uav.power_flight_payload_w_per_kg2 == 0.0
    assert uav.power_landed_w == 0.0
    assert uav.power_idle_w == 0.0
    assert uav.takeoff_time_s == 0.0
    assert uav.landing_time_s == 0.0
    assert uav.landing_canopy_cover_max == 0.3


def test_uav_cfg_negative_cruise_speed_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_uav(cruise_speed_ms=-1.0)


def test_uav_cfg_reserve_fraction_at_or_above_one_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_uav(reserve_fraction=1.0)
    with pytest.raises(pydantic.ValidationError):
        _make_uav(reserve_fraction=1.5)


def test_uav_cfg_zero_or_negative_dwell_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_uav(dwell_s=0.0)
    with pytest.raises(pydantic.ValidationError):
        _make_uav(dwell_s=-5.0)


def test_uav_cfg_unknown_field_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_uav(bogus_field=1.0)


# ---------------------------------------------------------------------------
# DisturbanceCfg extensions (backward compatibility with M1/M2 configs)
# ---------------------------------------------------------------------------


def test_disturbance_cfg_new_fields_have_defaults() -> None:
    disturbance = DisturbanceCfg(enabled=True, behavioral_suppression=True, masking=True)
    assert disturbance.suppression_amplitude == 0.0
    assert disturbance.radius_m == 50.0
    assert disturbance.recovery_time_s == 300.0
    assert disturbance.vertical_scale_m == 20.0


def test_disturbance_cfg_suppression_amplitude_out_of_range_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        DisturbanceCfg(
            enabled=True,
            behavioral_suppression=True,
            masking=True,
            suppression_amplitude=1.5,
        )
    with pytest.raises(pydantic.ValidationError):
        DisturbanceCfg(
            enabled=True,
            behavioral_suppression=True,
            masking=True,
            suppression_amplitude=-0.1,
        )


def test_disturbance_cfg_nonpositive_radius_or_recovery_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        DisturbanceCfg(enabled=True, behavioral_suppression=True, masking=True, radius_m=0.0)
    with pytest.raises(pydantic.ValidationError):
        DisturbanceCfg(
            enabled=True, behavioral_suppression=True, masking=True, recovery_time_s=-1.0
        )


def test_m2_static_config_still_loads_with_new_disturbance_defaults() -> None:
    cfg = load_config(_M2_EXPERIMENT_PATH)
    assert cfg.disturbance.suppression_amplitude == 0.0
    assert cfg.disturbance.radius_m == 50.0
    assert cfg.disturbance.recovery_time_s == 300.0
    assert cfg.disturbance.vertical_scale_m == 20.0
    assert cfg.platforms.static.enabled is True


# ---------------------------------------------------------------------------
# End-to-end m3_uav.yaml scenario
# ---------------------------------------------------------------------------


def test_m3_uav_experiment_config_loads() -> None:
    cfg = load_config(_M3_EXPERIMENT_PATH)
    assert cfg.platforms.uav.enabled is True
    assert cfg.platforms.uav.config == "configs/platforms/uav_default.yaml"
    assert cfg.platforms.static.enabled is False
    assert cfg.platforms.ugv.enabled is False
    assert cfg.disturbance.enabled is True
    assert cfg.disturbance.suppression_amplitude == 0.6
    assert cfg.disturbance.radius_m == 40.0
    assert cfg.disturbance.recovery_time_s == 300.0
    assert cfg.experiment.budget_type == "equal_time"

    uav_cfg = UAVCfg.from_yaml(_REPO_ROOT / cfg.platforms.uav.config)
    assert uav_cfg.n_waypoints == 12
    assert uav_cfg.recording_mode == "hover"

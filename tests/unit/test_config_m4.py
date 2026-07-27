"""Unit tests for the Milestone-4 configuration schema extensions.

Covers the UGV platform configuration (`UGVCfg`), the new
`TraversabilityCfg` block and `EnvironmentCfg.traversability_params` field,
and the end-to-end `configs/experiments/m4_ugv.yaml` scenario. Also confirms
Milestone-2/3 configurations still load unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pydantic
import pytest

from forest_acoustics.config import (
    EnvironmentCfg,
    SensorCfg,
    TraversabilityCfg,
    UGVCfg,
    load_config,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UGV_PATH = _REPO_ROOT / "configs" / "platforms" / "ugv_default.yaml"
_M4_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m4_ugv.yaml"
_M3_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m3_uav.yaml"
_M2_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m2_static.yaml"


def _make_sensor() -> SensorCfg:
    return SensorCfg(
        self_noise_db=18.0,
        passband_low_hz=50.0,
        passband_high_hz=15000.0,
        mounting_height_m=2.0,
    )


def _make_ugv(**overrides: Any) -> UGVCfg:
    """Construct a `UGVCfg` from minimal valid defaults, with overrides.

    Uses `model_validate` (rather than keyword construction) so that a
    plain `dict[str, Any]` of overrides can be merged in without mypy
    rejecting the loosely-typed `**kwargs` unpacking against `UGVCfg`'s
    precisely-typed `__init__` signature.
    """
    kwargs: dict[str, Any] = {
        "max_speed_ms": 1.0,
        "battery_wh": 2000.0,
        "power_drive_base_w": 40.0,
        "power_record_w": 8.0,
        "settling_time_s": 120.0,
        "dwell_s": 1800.0,
        "self_noise_transit_db": 50.0,
        "self_noise_settling_db": 35.0,
        "self_noise_recording_db": 22.0,
        "n_waypoints": 9,
        "sensor": _make_sensor(),
    }
    kwargs.update(overrides)
    return UGVCfg.model_validate(kwargs)


# ---------------------------------------------------------------------------
# UGVCfg
# ---------------------------------------------------------------------------


def test_ugv_cfg_from_yaml_loads_default() -> None:
    ugv = UGVCfg.from_yaml(_UGV_PATH)
    assert ugv.max_speed_ms == 1.0
    assert ugv.battery_wh == 2000.0
    assert ugv.reserve_fraction == 0.15
    assert ugv.payload_mass_kg == 5.0
    assert ugv.route_policy == "coverage"
    assert ugv.n_waypoints == 9
    assert ugv.dwell_s == 1800.0
    assert ugv.settling_time_s == 120.0
    assert ugv.mast_height_m == 2.0
    assert ugv.base_x_m is None
    assert ugv.base_y_m is None
    assert ugv.sensor.id == "ugv_default"
    assert ugv.self_noise_recording_db < ugv.self_noise_settling_db < ugv.self_noise_transit_db


def test_ugv_cfg_constructs_with_defaults() -> None:
    ugv = _make_ugv()
    assert ugv.reserve_fraction == 0.15
    assert ugv.payload_mass_kg == 5.0
    assert ugv.speed_payload_decay_per_kg == 0.02
    assert ugv.sensor_quality_gain_per_kg == 0.5
    assert ugv.power_drive_payload_w_per_kg == 0.0
    assert ugv.power_drive_speed_w_per_m2s2 == 0.0
    assert ugv.power_settle_w == 0.0
    assert ugv.power_idle_w == 0.0
    assert ugv.mast_height_m == 2.0
    assert ugv.route_policy == "coverage"


def test_ugv_cfg_negative_speed_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(max_speed_ms=-1.0)
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(max_speed_ms=0.0)


def test_ugv_cfg_reserve_fraction_at_or_above_one_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(reserve_fraction=1.0)
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(reserve_fraction=1.5)


def test_ugv_cfg_zero_or_negative_dwell_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(dwell_s=0.0)
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(dwell_s=-5.0)


def test_ugv_cfg_negative_settling_time_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(settling_time_s=-1.0)


def test_ugv_cfg_unknown_field_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        _make_ugv(bogus_field=1.0)


# ---------------------------------------------------------------------------
# TraversabilityCfg and EnvironmentCfg.traversability_params
# ---------------------------------------------------------------------------


def test_traversability_cfg_defaults() -> None:
    tcfg = TraversabilityCfg()
    assert tcfg.slope_coef == 5.0
    assert tcfg.roughness_coef == 3.0
    assert tcfg.vegetation_coef == 2.0
    assert tcfg.obstacle_coef == 8.0
    assert tcfg.intercept == 2.0
    assert tcfg.passable_threshold == 0.5
    assert tcfg.obstacle_density == 0.15
    assert tcfg.edge_distance_weight == 1.0
    assert tcfg.edge_slope_weight == 1.0
    assert tcfg.edge_roughness_weight == 1.0
    assert tcfg.edge_obstacle_weight == 1.0


def test_traversability_cfg_passable_threshold_boundary_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        TraversabilityCfg(passable_threshold=0.0)
    with pytest.raises(pydantic.ValidationError):
        TraversabilityCfg(passable_threshold=1.0)


def test_traversability_cfg_negative_coef_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        TraversabilityCfg(slope_coef=-1.0)
    with pytest.raises(pydantic.ValidationError):
        TraversabilityCfg(obstacle_density=-0.1)
    with pytest.raises(pydantic.ValidationError):
        TraversabilityCfg(obstacle_density=1.1)


def test_environment_cfg_traversability_params_defaults_to_none() -> None:
    env = EnvironmentCfg.model_validate(
        {
            "map_type": "synthetic",
            "width_m": 100.0,
            "height_m": 100.0,
            "resolution_m": 10.0,
            "traversability": "medium",
            "canopy": {"mean_height_m": 25.0, "std_height_m": 5.0},
        }
    )
    assert env.traversability_params is None
    # Existing string field is untouched by the new optional block.
    assert env.traversability == "medium"


def test_environment_cfg_accepts_explicit_traversability_params() -> None:
    env = EnvironmentCfg.model_validate(
        {
            "map_type": "synthetic",
            "width_m": 100.0,
            "height_m": 100.0,
            "resolution_m": 10.0,
            "traversability": "medium",
            "canopy": {"mean_height_m": 25.0, "std_height_m": 5.0},
            "traversability_params": {"obstacle_density": 0.3},
        }
    )
    assert env.traversability_params is not None
    assert env.traversability_params.obstacle_density == 0.3
    assert env.traversability_params.slope_coef == 5.0  # unset field falls back to default


def test_m2_and_m3_configs_still_load_with_traversability_params_none() -> None:
    cfg2 = load_config(_M2_EXPERIMENT_PATH)
    assert cfg2.environment.traversability_params is None

    cfg3 = load_config(_M3_EXPERIMENT_PATH)
    assert cfg3.environment.traversability_params is None


# ---------------------------------------------------------------------------
# End-to-end m4_ugv.yaml scenario
# ---------------------------------------------------------------------------


def test_m4_ugv_experiment_config_loads() -> None:
    cfg = load_config(_M4_EXPERIMENT_PATH)
    assert cfg.platforms.ugv.enabled is True
    assert cfg.platforms.ugv.config == "configs/platforms/ugv_default.yaml"
    assert cfg.platforms.static.enabled is False
    assert cfg.platforms.uav.enabled is False
    assert cfg.disturbance.enabled is True
    assert cfg.disturbance.suppression_amplitude == 0.6
    assert cfg.disturbance.radius_m == 40.0
    assert cfg.disturbance.recovery_time_s == 300.0
    assert cfg.experiment.budget_type == "equal_time"
    assert cfg.environment.traversability_params is not None
    assert cfg.environment.traversability_params.obstacle_density == 0.05
    assert cfg.environment.traversability_params.passable_threshold == 0.5
    assert cfg.environment.traversability_params.intercept == 2.5

    ugv_cfg = UGVCfg.from_yaml(_REPO_ROOT / cfg.platforms.ugv.config)
    assert ugv_cfg.n_waypoints == 9
    assert ugv_cfg.route_policy == "coverage"

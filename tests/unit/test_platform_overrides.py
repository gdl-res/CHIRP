"""Tests for ``platforms.<p>.overrides`` (WP1 of the platform-sensitivity program).

The overrides field exists so that platform-internal parameters -- station
count, UAV self-noise and dwell, UGV dwell and sensor payload -- can be swept
as experiment factors. The manifest machinery merges into ``RunConfig``, and
``PlatformCfg`` holds only a *path* to the platform file, so without this hook
a sweep would need one near-duplicate YAML per factor level.

Three properties matter and are pinned here:

1. the override actually reaches the prepared platform config (a sweep whose
   parameter never reaches the observation model is worse than no sweep);
2. a typo fails loudly rather than being silently ignored;
3. the override does not perturb the latent truth, so paired replications stay
   comparable across factor levels (also pinned from the digest side in
   ``test_truth.py``).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _load_yaml_mapping,
    deep_merge,
    resolved_config_dict,
)
from forest_acoustics.config.models import (
    PlatformCfg,
    RunConfig,
    StaticStationCfg,
    UAVCfg,
    UGVCfg,
)
from forest_acoustics.config.validation import validate_config
from forest_acoustics.platforms.budget import apply_platform_overrides, prepare_platform_cfg

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}
PLATFORM_MODELS = {"static": StaticStationCfg, "uav": UAVCfg, "ugv": UGVCfg}


def make_config(platform: str, overrides: dict | None = None, **extra: dict) -> RunConfig:
    """A small config with `platform` enabled and `overrides` attached to it."""
    platforms: dict[str, dict] = {p: {"enabled": False} for p in PLATFORM_CONFIGS}
    platforms[platform] = {"enabled": True, "config": PLATFORM_CONFIGS[platform]}
    if overrides is not None:
        platforms[platform]["overrides"] = overrides
    base = {
        "simulation": {"duration_s": 3600, "replications": 2, "master_seed": 4321},
        "environment": {"width_m": 400, "height_m": 400, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": platforms,
        # equal_calendar_time is the corrected model's uncapped budget: it leaves
        # the unit count alone, so these tests see the override, not a budget
        # rescaling of it. (The default base.yaml uses the legacy equal_cost,
        # which solves n_stations from a cost target and would mask the override.)
        "experiment": {
            "budget_type": "equal_calendar_time",
            "support": {"spacing_m": 100.0},
        },
    }
    merged = deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    merged = deep_merge(merged, extra)
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


def prepared(platform: str, overrides: dict | None = None, **extra: dict):
    """Load `platform`'s YAML and run it through the full preparation chain."""
    cfg = make_config(platform, overrides, **extra)
    loaded = PLATFORM_MODELS[platform].from_yaml(PLATFORM_CONFIGS[platform])
    return prepare_platform_cfg(platform, loaded, cfg)


def test_platform_cfg_round_trips_overrides() -> None:
    cfg = PlatformCfg.model_validate(
        {"enabled": True, "config": "x.yaml", "overrides": {"n_stations": 8}}
    )
    assert cfg.overrides == {"n_stations": 8}
    assert PlatformCfg.model_validate(cfg.model_dump()).overrides == {"n_stations": 8}


def test_overrides_default_to_none_and_change_nothing() -> None:
    """Absent overrides leave the loaded config byte-identical (no regression)."""
    assert PlatformCfg(enabled=True).overrides is None
    assert prepared("static") == StaticStationCfg.from_yaml(PLATFORM_CONFIGS["static"])


@pytest.mark.parametrize(
    ("platform", "overrides", "field", "expected"),
    [
        ("static", {"n_stations": 24}, "n_stations", 24),
        ("uav", {"self_noise_hover_db": 35.0}, "self_noise_hover_db", 35.0),
        ("uav", {"dwell_s": 2400.0}, "dwell_s", 2400.0),
        ("ugv", {"dwell_s": 7200.0}, "dwell_s", 7200.0),
        ("ugv", {"sensor_quality_gain_per_kg": 0.75}, "sensor_quality_gain_per_kg", 0.75),
    ],
)
def test_scalar_override_reaches_the_prepared_config(
    platform: str, overrides: dict, field: str, expected: float
) -> None:
    assert getattr(prepared(platform, overrides), field) == expected


def test_nested_override_merges_rather_than_replacing_the_sensor() -> None:
    """A sensor sub-field override must leave the rest of the sensor block intact."""
    baseline = UGVCfg.from_yaml(PLATFORM_CONFIGS["ugv"]).sensor
    sensor = prepared("ugv", {"sensor": {"self_noise_db": 14.0, "array_gain_db": 9.0}}).sensor
    assert (sensor.self_noise_db, sensor.array_gain_db) == (14.0, 9.0)
    assert sensor.id == baseline.id
    assert sensor.passband_low_hz == baseline.passband_low_hz
    assert sensor.mounting_height_m == baseline.mounting_height_m
    assert sensor.array_size == baseline.array_size


def test_unknown_override_field_fails_loudly() -> None:
    with pytest.raises(ValidationError, match="n_statons"):
        prepared("static", {"n_statons": 8})


def test_out_of_range_override_fails_loudly() -> None:
    with pytest.raises(ValidationError, match="n_stations"):
        prepared("static", {"n_stations": 0})


def test_sensor_override_under_equal_sensor_regime_raises() -> None:
    """`equal` replaces the whole sensor, so a sensor override there is a silent no-op."""
    with pytest.raises(ValueError, match="sensor_regime is 'equal'"):
        prepared(
            "ugv",
            {"sensor": {"array_gain_db": 9.0}},
            experiment={"sensor_regime": "equal"},
        )
    with pytest.raises(ValueError, match="sensor_regime is 'equal'"):
        prepared(
            "ugv",
            {"sensor_quality_gain_per_kg": 0.75},
            experiment={"sensor_regime": "equal"},
        )


def test_non_sensor_override_under_equal_sensor_regime_is_allowed() -> None:
    """The guard is scoped to what `equal` would actually clobber."""
    cfg = prepared("ugv", {"dwell_s": 3600.0}, experiment={"sensor_regime": "equal"})
    assert cfg.dwell_s == 3600.0
    assert cfg.sensor.self_noise_db == 20.0  # the reference microphone still applies
    assert cfg.sensor_quality_gain_per_kg == 0.0


def test_overrides_appear_in_the_resolved_config() -> None:
    """Provenance: a saved resolved_config.yaml must record what was swept."""
    cfg = make_config("uav", {"self_noise_hover_db": 35.0})
    assert resolved_config_dict(cfg)["platforms"]["uav"]["overrides"] == {
        "self_noise_hover_db": 35.0
    }


def test_apply_platform_overrides_is_a_no_op_for_other_platforms() -> None:
    """Overrides are read from the platform being prepared, not from any other."""
    cfg = make_config("uav", {"dwell_s": 2400.0})
    loaded = StaticStationCfg.from_yaml(PLATFORM_CONFIGS["static"])
    assert apply_platform_overrides("static", loaded, cfg) == loaded

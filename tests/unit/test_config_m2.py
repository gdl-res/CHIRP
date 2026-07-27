"""Unit tests for the Milestone-2 configuration schema extensions.

Covers species/guild, sensor, and static-station configuration models plus
their `from_yaml` loaders, the new `AcousticsCfg` fields, and the
end-to-end `configs/experiments/m2_static.yaml` scenario.
"""

from __future__ import annotations

from pathlib import Path

import pydantic
import pytest

from forest_acoustics.config import (
    AcousticsCfg,
    SensorCfg,
    SpeciesConfig,
    StaticStationCfg,
    load_config,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SPECIES_PATH = _REPO_ROOT / "configs" / "species" / "default_guilds.yaml"
_SENSOR_PATH = _REPO_ROOT / "configs" / "sensors" / "default.yaml"
_STATIC_PATH = _REPO_ROOT / "configs" / "platforms" / "static_default.yaml"
_M2_EXPERIMENT_PATH = _REPO_ROOT / "configs" / "experiments" / "m2_static.yaml"


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# SpeciesConfig / GuildCfg
# ---------------------------------------------------------------------------


def test_species_config_from_yaml_loads_default_guilds() -> None:
    species = SpeciesConfig.from_yaml(_SPECIES_PATH)
    assert len(species.guilds) == 4
    ids = [g.id for g in species.guilds]
    assert len(ids) == len(set(ids))
    assert "rare_canopy" in ids
    rare = next(g for g in species.guilds if g.id == "rare_canopy")
    assert rare.rare is True
    assert rare.vertical.z_max_m > rare.vertical.z_min_m


def test_species_config_duplicate_ids_raise(tmp_path: Path) -> None:
    dup_yaml = """
guilds:
  - id: a
    occupancy: {intercept_logit: 0.0}
    vertical: {z_min_m: 0.0, z_max_m: 1.0, mean_m: 0.5, sd_m: 0.1}
    calling: {base_rate_per_hour: 1.0}
    source: {level_db_mean: 80.0, center_frequency_hz: 1000.0,
              bandwidth_hz: 100.0, duration_s_mean: 0.2}
  - id: a
    occupancy: {intercept_logit: 0.0}
    vertical: {z_min_m: 0.0, z_max_m: 1.0, mean_m: 0.5, sd_m: 0.1}
    calling: {base_rate_per_hour: 1.0}
    source: {level_db_mean: 80.0, center_frequency_hz: 1000.0,
              bandwidth_hz: 100.0, duration_s_mean: 0.2}
"""
    path = _write(tmp_path, "dup.yaml", dup_yaml)
    with pytest.raises(pydantic.ValidationError):
        SpeciesConfig.from_yaml(path)


def test_species_config_z_max_not_greater_than_z_min_raises(tmp_path: Path) -> None:
    bad_yaml = """
guilds:
  - id: a
    occupancy: {intercept_logit: 0.0}
    vertical: {z_min_m: 5.0, z_max_m: 5.0, mean_m: 5.0, sd_m: 0.1}
    calling: {base_rate_per_hour: 1.0}
    source: {level_db_mean: 80.0, center_frequency_hz: 1000.0,
              bandwidth_hz: 100.0, duration_s_mean: 0.2}
"""
    path = _write(tmp_path, "bad_vertical.yaml", bad_yaml)
    with pytest.raises(pydantic.ValidationError):
        SpeciesConfig.from_yaml(path)


def test_species_config_negative_calling_rate_raises(tmp_path: Path) -> None:
    bad_yaml = """
guilds:
  - id: a
    occupancy: {intercept_logit: 0.0}
    vertical: {z_min_m: 0.0, z_max_m: 1.0, mean_m: 0.5, sd_m: 0.1}
    calling: {base_rate_per_hour: -1.0}
    source: {level_db_mean: 80.0, center_frequency_hz: 1000.0,
              bandwidth_hz: 100.0, duration_s_mean: 0.2}
"""
    path = _write(tmp_path, "bad_calling.yaml", bad_yaml)
    with pytest.raises(pydantic.ValidationError):
        SpeciesConfig.from_yaml(path)


def test_species_config_empty_guild_list_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "empty.yaml", "guilds: []\n")
    with pytest.raises(pydantic.ValidationError):
        SpeciesConfig.from_yaml(path)


# ---------------------------------------------------------------------------
# SensorCfg
# ---------------------------------------------------------------------------


def test_sensor_cfg_from_yaml_loads_default() -> None:
    sensor = SensorCfg.from_yaml(_SENSOR_PATH)
    assert sensor.id == "default"
    assert sensor.self_noise_db == 20.0
    assert sensor.passband_high_hz > sensor.passband_low_hz
    assert sensor.mounting_height_m == 1.5


def test_sensor_cfg_bad_passband_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        SensorCfg(
            self_noise_db=20.0,
            passband_low_hz=1000.0,
            passband_high_hz=500.0,
            mounting_height_m=1.0,
        )


# ---------------------------------------------------------------------------
# StaticStationCfg
# ---------------------------------------------------------------------------


def test_static_station_cfg_from_yaml_loads_default() -> None:
    static = StaticStationCfg.from_yaml(_STATIC_PATH)
    assert static.n_stations == 16
    assert static.placement == "grid"
    assert static.recording == "continuous"
    assert static.occasions == 6
    assert static.occasion_length_s == 3600.0
    assert static.sensor.id == "static_default"
    assert static.budget_matched is False


def test_static_station_cfg_zero_stations_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        StaticStationCfg(
            n_stations=0,
            occasion_length_s=3600.0,
            sensor=SensorCfg(
                self_noise_db=20.0,
                passband_low_hz=100.0,
                passband_high_hz=1000.0,
                mounting_height_m=1.0,
            ),
        )


def test_static_station_cfg_duty_cycle_out_of_range_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        StaticStationCfg(
            n_stations=1,
            duty_cycle=1.5,
            occasion_length_s=3600.0,
            sensor=SensorCfg(
                self_noise_db=20.0,
                passband_low_hz=100.0,
                passband_high_hz=1000.0,
                mounting_height_m=1.0,
            ),
        )


# ---------------------------------------------------------------------------
# AcousticsCfg extensions (backward compatibility with M1 configs)
# ---------------------------------------------------------------------------


def test_acoustics_cfg_new_fields_have_defaults() -> None:
    acoustics = AcousticsCfg(
        propagation_model="band_attenuation",
        stochastic_sd_db=2.0,
        ambient_noise_model="diel_habitat",
    )
    assert acoustics.spreading_exponent_db == 20.0
    assert acoustics.air_absorption_db_per_m == 0.0
    assert acoustics.veg_attenuation_db_per_m == 0.0
    assert acoustics.detection_beta0 == -5.0
    assert acoustics.detection_beta1 == 0.5
    assert acoustics.ambient_noise is None


def test_m1_smoke_config_still_loads_with_new_acoustics_defaults() -> None:
    smoke_path = _REPO_ROOT / "configs" / "experiments" / "smoke.yaml"
    cfg = load_config(smoke_path)
    assert cfg.acoustics.spreading_exponent_db == 20.0
    assert cfg.acoustics.ambient_noise is None


def test_acoustics_cfg_negative_attenuation_raises() -> None:
    with pytest.raises(pydantic.ValidationError):
        AcousticsCfg(
            propagation_model="band_attenuation",
            stochastic_sd_db=2.0,
            ambient_noise_model="diel_habitat",
            veg_attenuation_db_per_m=-1.0,
        )


# ---------------------------------------------------------------------------
# End-to-end m2_static.yaml scenario
# ---------------------------------------------------------------------------


def test_m2_static_experiment_config_loads() -> None:
    cfg = load_config(_M2_EXPERIMENT_PATH)
    assert cfg.platforms.static.enabled is True
    assert cfg.platforms.static.config == "configs/platforms/static_default.yaml"
    assert cfg.platforms.uav.enabled is False
    assert cfg.platforms.ugv.enabled is False
    assert cfg.community.species_config == "configs/species/default_guilds.yaml"
    assert cfg.environment.width_m == 400
    assert cfg.environment.resolution_m == 20

    # The referenced species/static configs should themselves load cleanly.
    species = SpeciesConfig.from_yaml(_REPO_ROOT / cfg.community.species_config)
    assert len(species.guilds) == 4
    static_cfg = StaticStationCfg.from_yaml(_REPO_ROOT / cfg.platforms.static.config)
    assert static_cfg.n_stations == 16

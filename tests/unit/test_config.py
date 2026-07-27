"""Unit tests for the configuration schema, loading, and validation layer."""

from __future__ import annotations

from pathlib import Path

import pydantic
import pytest
import yaml

from forest_acoustics.config import (
    BudgetType,
    ConfigError,
    RunConfig,
    dump_resolved_config,
    load_config,
    resolved_config_dict,
    validate_config,
)
from forest_acoustics.config.loading import DEFAULT_CONFIG_PATH

MINIMAL_USER_CONFIG = """
simulation:
  duration_s: 10
  timestep_s: 1
  master_seed: 1
  replications: 1
"""


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_defaults_file_exists_and_is_itself_loadable() -> None:
    assert DEFAULT_CONFIG_PATH.is_file()
    # An empty user override should just reproduce the defaults verbatim.
    cfg = RunConfig.model_validate(yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()))
    assert cfg.simulation.duration_s == 604800


def test_load_config_applies_defaults_for_omitted_fields(tmp_path: Path) -> None:
    user_path = _write(tmp_path, "user.yaml", MINIMAL_USER_CONFIG)
    cfg = load_config(user_path)

    assert isinstance(cfg, RunConfig)
    # Overridden by the user config.
    assert cfg.simulation.duration_s == 10
    assert cfg.simulation.replications == 1
    # Not present in the user config -> falls back to base.yaml defaults.
    assert cfg.environment.width_m == 2000
    assert cfg.environment.canopy.mean_height_m == 25
    assert cfg.experiment.budget_type == BudgetType.equal_cost
    assert cfg.platforms.uav.enabled is True


def test_user_values_deep_merge_over_defaults(tmp_path: Path) -> None:
    user_yaml = """
environment:
  canopy:
    mean_height_m: 40
platforms:
  uav:
    enabled: false
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    cfg = load_config(user_path)

    # Overridden nested field.
    assert cfg.environment.canopy.mean_height_m == 40
    # Sibling field within the same nested mapping retains its default.
    assert cfg.environment.canopy.std_height_m == 5
    # Sibling top-level fields within `environment` retain their defaults.
    assert cfg.environment.width_m == 2000
    assert cfg.environment.map_type == "synthetic"
    # Overridden platform flag.
    assert cfg.platforms.uav.enabled is False
    # Sibling platforms retain their defaults.
    assert cfg.platforms.static.enabled is True
    assert cfg.platforms.ugv.enabled is True


def test_dump_resolved_config_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    user_path = _write(tmp_path, "user.yaml", MINIMAL_USER_CONFIG)
    cfg = load_config(user_path)

    out1 = tmp_path / "resolved1.yaml"
    out2 = tmp_path / "resolved2.yaml"
    dump_resolved_config(cfg, out1)
    dump_resolved_config(cfg, out2)

    text1 = out1.read_text(encoding="utf-8")
    text2 = out2.read_text(encoding="utf-8")
    assert text1 == text2  # byte-identical across repeated dumps

    reparsed = yaml.safe_load(text1)
    assert reparsed == resolved_config_dict(cfg)


def test_invalid_budget_type_raises(tmp_path: Path) -> None:
    user_yaml = """
experiment:
  priority: 1
  budget_type: not_a_real_budget
  output_dir: results/x
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    with pytest.raises(pydantic.ValidationError):
        load_config(user_path)


def test_zero_resolution_raises(tmp_path: Path) -> None:
    user_yaml = """
environment:
  resolution_m: 0
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    with pytest.raises(pydantic.ValidationError):
        load_config(user_path)


def test_non_divisible_grid_raises(tmp_path: Path) -> None:
    user_yaml = """
environment:
  width_m: 2005
  resolution_m: 10
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    with pytest.raises(ConfigError):
        load_config(user_path)


def test_all_platforms_disabled_raises(tmp_path: Path) -> None:
    user_yaml = """
platforms:
  static:
    enabled: false
  uav:
    enabled: false
  ugv:
    enabled: false
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    with pytest.raises(ConfigError):
        load_config(user_path)


def test_negative_seed_raises(tmp_path: Path) -> None:
    user_yaml = """
simulation:
  master_seed: -1
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    with pytest.raises(pydantic.ValidationError):
        load_config(user_path)


def test_unknown_field_rejected(tmp_path: Path) -> None:
    user_yaml = """
simulation:
  not_a_real_field: 1
"""
    user_path = _write(tmp_path, "user.yaml", user_yaml)
    with pytest.raises(pydantic.ValidationError):
        load_config(user_path)


def test_validate_config_directly_on_manually_built_runconfig() -> None:
    """validate_config should also guard a RunConfig built without load_config."""
    good = RunConfig.model_validate(yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()))
    validate_config(good)  # should not raise

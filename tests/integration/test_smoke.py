"""Integration test for the Milestone-1 smoke scenario.

Exercises the full config -> seeds -> engine -> IO -> provenance path using
`configs/experiments/smoke.yaml`, and verifies that the engine is fully
deterministic: identical resolved config -> byte-identical result tables,
regardless of output directory.
"""

from __future__ import annotations

from pathlib import Path

from forest_acoustics.config import load_config
from forest_acoustics.io import PROVENANCE_COLUMNS, read_parquet
from forest_acoustics.simulation.engine import make_run_id, run_simulation

SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"


def test_smoke_config_loads() -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    assert cfg.simulation.replications == 3
    assert cfg.experiment.priority == 0


def test_run_simulation_produces_expected_output_tree(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    assert output_dir == tmp_path / "a"

    for filename in (
        "resolved_config.yaml",
        "software_environment.txt",
        "manifest.json",
        "replication_metrics.parquet",
        "aggregated_metrics.parquet",
        "scenario_table.parquet",
        "failures.parquet",
    ):
        assert (output_dir / filename).is_file(), f"missing {filename}"

    for subdir in ("logs", "checkpoints", "figures"):
        assert (output_dir / subdir).is_dir()


def test_replication_metrics_schema_and_row_count(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")

    for col in PROVENANCE_COLUMNS:
        assert col in frame.columns

    n_platforms = 3  # static, uav, ugv all enabled in the smoke config
    n_replications = cfg.simulation.replications
    assert len(frame) == n_platforms * n_replications

    assert set(frame["platform"].unique()) == {"static", "uav", "ugv"}
    assert set(frame["status"].unique()) == {"completed"}


def test_run_simulation_is_deterministic(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)

    dir_a = run_simulation(cfg, tmp_path / "a")
    dir_b = run_simulation(cfg, tmp_path / "b")

    for filename in ("replication_metrics.parquet", "aggregated_metrics.parquet"):
        frame_a = read_parquet(dir_a / filename).sort_index(axis=1)
        frame_b = read_parquet(dir_b / filename).sort_index(axis=1)
        sort_keys = ("scenario_id", "platform", "replication_id")
        sort_cols = [c for c in sort_keys if c in frame_a.columns]
        frame_a = frame_a.sort_values(by=sort_cols, kind="stable").reset_index(drop=True)
        frame_b = frame_b.sort_values(by=sort_cols, kind="stable").reset_index(drop=True)
        assert frame_a.equals(frame_b), f"{filename} differs between runs"

    assert make_run_id(cfg) == make_run_id(cfg)


def test_make_run_id_differs_with_master_seed() -> None:
    base_cfg = load_config(SMOKE_CONFIG_PATH)

    # Build a config identical to `base_cfg` in every field except
    # `simulation.master_seed`, via an in-memory pydantic copy (no extra
    # YAML file needed, since `load_config` always requires every section
    # to resolve against `configs/defaults/base.yaml`).
    other_cfg = base_cfg.model_copy(
        update={"simulation": base_cfg.simulation.model_copy(update={"master_seed": 1})}
    )

    assert base_cfg.simulation.master_seed != other_cfg.simulation.master_seed
    assert make_run_id(base_cfg) != make_run_id(other_cfg)

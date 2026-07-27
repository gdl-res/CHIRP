"""Unit tests for the provenance and results I/O layer."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import forest_acoustics
from forest_acoustics.io import metadata, results


def test_create_output_tree_creates_subdirs(tmp_path: Path) -> None:
    output_dir = tmp_path / "run_001"
    returned = results.create_output_tree(output_dir)

    assert returned == output_dir
    assert output_dir.is_dir()
    for subdir in ("logs", "checkpoints", "figures"):
        assert (output_dir / subdir).is_dir()


def test_create_output_tree_is_idempotent(tmp_path: Path) -> None:
    output_dir = tmp_path / "run_002"
    results.create_output_tree(output_dir)
    # Calling again must not raise.
    results.create_output_tree(output_dir)
    assert (output_dir / "logs").is_dir()


def test_write_software_environment(tmp_path: Path) -> None:
    path = metadata.write_software_environment(tmp_path)

    assert path == tmp_path / "software_environment.txt"
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line]

    keys = [line.split(":", 1)[0] for line in lines]
    assert keys == sorted(keys)

    env = dict(line.split(": ", 1) for line in lines)
    assert "python_version" in env
    assert env["python_version"][0].isdigit()
    assert env["forest_acoustics"] == forest_acoustics.__version__


def test_write_manifest_contains_required_fields(tmp_path: Path) -> None:
    config_dict = {"simulation": {"master_seed": 42, "duration_s": 10.0}}
    path = metadata.write_manifest(
        tmp_path,
        run_id="run-abc",
        config_dict=config_dict,
        master_seed=42,
        simulator_version=metadata.simulator_version(),
    )

    assert path == tmp_path / "manifest.json"
    with path.open(encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["run_id"] == "run-abc"
    assert manifest["master_seed"] == 42
    assert manifest["simulator_version"] == metadata.simulator_version()
    assert manifest["status"] == "completed"
    assert manifest["config"] == config_dict
    assert "created_utc" in manifest


def _sample_replication_rows() -> list[dict]:
    return [
        {
            "scenario_id": "scenario_b",
            "replication_id": 0,
            "seed": 2,
            "platform": "uav",
            "policy": "nearest",
            "budget_type": "equal_cost",
            "simulator_version": "0.1.0",
            "status": "ok",
            "richness_recall": 0.5,
            "energy_j": 100.0,
        },
        {
            "scenario_id": "scenario_a",
            "replication_id": 1,
            "seed": 1,
            "platform": "static",
            "policy": "fixed",
            "budget_type": "equal_cost",
            "simulator_version": "0.1.0",
            "status": "ok",
            "richness_recall": 0.9,
            "energy_j": 0.0,
        },
        {
            "scenario_id": "scenario_a",
            "replication_id": 0,
            "seed": 0,
            "platform": "static",
            "policy": "fixed",
            "budget_type": "equal_cost",
            "simulator_version": "0.1.0",
            "status": "ok",
            "richness_recall": 0.8,
            "energy_j": 0.0,
        },
    ]


def test_write_replication_metrics_column_order_and_sorting(tmp_path: Path) -> None:
    rows = _sample_replication_rows()
    path = results.write_replication_metrics(rows, tmp_path)

    frame = results.read_parquet(path)

    expected_columns = results.PROVENANCE_COLUMNS + ["energy_j", "richness_recall"]
    assert list(frame.columns) == expected_columns

    assert list(zip(frame["scenario_id"], frame["replication_id"], strict=True)) == [
        ("scenario_a", 0),
        ("scenario_a", 1),
        ("scenario_b", 0),
    ]


def test_write_replication_metrics_is_deterministic(tmp_path: Path) -> None:
    rows = _sample_replication_rows()

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    path_a = results.write_replication_metrics(rows, dir_a)
    path_b = results.write_replication_metrics(rows, dir_b)

    frame_a = results.read_parquet(path_a)
    frame_b = results.read_parquet(path_b)

    assert frame_a.equals(frame_b)

    # Re-writing to the same location twice must also be identical.
    path_a_again = results.write_replication_metrics(rows, dir_a)
    frame_a_again = results.read_parquet(path_a_again)
    assert frame_a.equals(frame_a_again)


def test_write_scenario_table(tmp_path: Path) -> None:
    rows = [
        {
            "scenario_id": "scenario_a",
            "replication_id": 0,
            "seed": 0,
            "platform": "static",
            "policy": "fixed",
            "budget_type": "equal_cost",
            "simulator_version": "0.1.0",
            "status": "ok",
            "area_m2": 1000.0,
        }
    ]
    path = results.write_scenario_table(rows, tmp_path)
    frame = results.read_parquet(path)
    assert list(frame.columns) == results.PROVENANCE_COLUMNS + ["area_m2"]


def test_write_aggregated_metrics(tmp_path: Path) -> None:
    rows = [
        {
            "scenario_id": "scenario_a",
            "replication_id": None,
            "seed": None,
            "platform": "static",
            "policy": "fixed",
            "budget_type": "equal_cost",
            "simulator_version": "0.1.0",
            "status": "ok",
            "mean_richness_recall": 0.85,
        }
    ]
    path = results.write_aggregated_metrics(rows, tmp_path)
    frame = results.read_parquet(path)
    assert "mean_richness_recall" in frame.columns


def test_write_failures_empty_produces_readable_table(tmp_path: Path) -> None:
    path = results.write_failures([], tmp_path)
    frame = results.read_parquet(path)

    assert len(frame) == 0
    for col in results.PROVENANCE_COLUMNS:
        assert col in frame.columns
    assert "error" in frame.columns


def test_write_failures_nonempty(tmp_path: Path) -> None:
    rows = [
        {
            "scenario_id": "scenario_a",
            "replication_id": 0,
            "seed": 0,
            "platform": "ugv",
            "policy": "coverage",
            "budget_type": "equal_time",
            "simulator_version": "0.1.0",
            "status": "failed",
            "error": "unreachable target",
        }
    ]
    path = results.write_failures(rows, tmp_path)
    frame = results.read_parquet(path)
    assert len(frame) == 1
    assert frame.loc[0, "error"] == "unreachable target"


def test_get_logger_no_duplicate_handlers() -> None:
    logger_a = results.get_logger("forest_acoustics.test_io")
    n_handlers_first = len(logger_a.handlers)

    logger_b = results.get_logger("forest_acoustics.test_io")
    n_handlers_second = len(logger_b.handlers)

    assert logger_a is logger_b
    assert n_handlers_first == n_handlers_second == 1
    assert isinstance(logger_a.handlers[0], logging.StreamHandler)

"""Integration tests for the Milestone-5 experiment-batch executor.

Covers `forest_acoustics.experiments.runner.run_experiment`: full-matrix
completion, the fresh-vs-resume contract, failure capture + subsequent
recovery via resume, and cross-run reproducibility. Uses a tiny 2-cell
manifest (platform: [static, uav], replications: 1) built on top of the
existing `configs/experiments/pilot_base.yaml` base config so the test suite
stays fast.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from forest_acoustics.config import ExperimentManifest
from forest_acoustics.experiments import experiment_platform, run_experiment
from forest_acoustics.experiments.matrix import generate_scenarios
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.checkpoint import read_completed


def _tiny_manifest(output_dir: Path, *, name: str = "runner_test") -> ExperimentManifest:
    """A 2-cell manifest (platform: static, uav) over `pilot_base.yaml`."""
    kwargs: dict[str, Any] = {
        "name": name,
        "base_config": "configs/experiments/pilot_base.yaml",
        "output_dir": str(output_dir),
        "replications": 1,
        "master_seed": 20260727,
        "factors": {"platform": ["static", "uav"]},
        "levels": {
            "platform": {
                "static": {
                    "platforms": {
                        "static": {
                            "enabled": True,
                            "config": "configs/platforms/static_default.yaml",
                        },
                        "uav": {"enabled": False},
                        "ugv": {"enabled": False},
                    }
                },
                "uav": {
                    "platforms": {
                        "static": {"enabled": False},
                        "uav": {
                            "enabled": True,
                            "config": "configs/platforms/uav_default.yaml",
                        },
                        "ugv": {"enabled": False},
                    }
                },
            }
        },
    }
    return ExperimentManifest.model_validate(kwargs)


# ---------------------------------------------------------------------------
# Full-matrix completion + output-directory contract
# ---------------------------------------------------------------------------


def test_run_experiment_completes_and_writes_contract(tmp_path: Path) -> None:
    manifest = _tiny_manifest(tmp_path / "unused_default")
    output_dir = tmp_path / "exp"

    result_dir = run_experiment(manifest, output_dir=output_dir)

    assert result_dir == output_dir
    cells = generate_scenarios(manifest)
    assert len(cells) == 2

    for cell in cells:
        cell_metrics = output_dir / "cells" / cell.scenario_id / "replication_metrics.parquet"
        assert cell_metrics.is_file()
        frame = read_parquet(cell_metrics)
        assert len(frame) == 1  # replications=1

    scenario_table = read_parquet(output_dir / "scenario_table.parquet")
    assert len(scenario_table) == 2
    assert set(scenario_table["scenario_id"]) == {c.scenario_id for c in cells}
    assert set(scenario_table["platform"]) == {"static", "uav"}
    assert set(scenario_table["status"]) == {"completed"}
    assert "factor_platform" in scenario_table.columns
    assert "n_replications" in scenario_table.columns
    assert set(scenario_table["n_replications"]) == {1}

    completed = read_completed(output_dir)
    assert completed == {c.scenario_id for c in cells}

    failures = read_parquet(output_dir / "failures.parquet")
    assert failures.empty
    assert "error" in failures.columns
    assert "scenario_id" in failures.columns

    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "resolved_manifest.yaml").is_file()


def test_experiment_platform_matches_scenario_table(tmp_path: Path) -> None:
    manifest = _tiny_manifest(tmp_path / "unused_default")
    output_dir = tmp_path / "exp"
    run_experiment(manifest, output_dir=output_dir)

    for cell in generate_scenarios(manifest):
        assert experiment_platform(cell.config) == cell.factor_levels["platform"]


def test_run_experiment_defaults_output_dir_to_manifest(tmp_path: Path) -> None:
    default_dir = tmp_path / "from_manifest"
    manifest = _tiny_manifest(default_dir)

    result_dir = run_experiment(manifest)

    assert result_dir == default_dir
    assert (default_dir / "scenario_table.parquet").is_file()


# ---------------------------------------------------------------------------
# Resume: interrupted cell is re-run, completed cells are skipped
# ---------------------------------------------------------------------------


def test_resume_reruns_only_missing_cell(tmp_path: Path) -> None:
    manifest = _tiny_manifest(tmp_path / "unused_default")
    output_dir = tmp_path / "exp"
    run_experiment(manifest, output_dir=output_dir)

    cells = generate_scenarios(manifest)
    static_cell = next(c for c in cells if c.factor_levels["platform"] == "static")
    uav_cell = next(c for c in cells if c.factor_levels["platform"] == "uav")

    static_metrics_path = (
        output_dir / "cells" / static_cell.scenario_id / "replication_metrics.parquet"
    )
    static_mtime_before = static_metrics_path.stat().st_mtime_ns

    # Simulate an interrupted batch: the uav cell's output directory is
    # deleted and its scenario_id is removed from the checkpoint, but the
    # static cell's checkpoint entry and output directory are left intact.
    import shutil

    uav_cell_dir = output_dir / "cells" / uav_cell.scenario_id
    shutil.rmtree(uav_cell_dir)
    completed_before = read_completed(output_dir)
    assert uav_cell.scenario_id in completed_before
    remaining = completed_before - {uav_cell.scenario_id}
    from forest_acoustics.simulation.checkpoint import write_checkpoint

    write_checkpoint(output_dir, remaining)

    result_dir = run_experiment(manifest, output_dir=output_dir, resume=True)

    assert result_dir == output_dir
    # The static cell was skipped: its replication_metrics.parquet was never
    # rewritten.
    assert static_metrics_path.stat().st_mtime_ns == static_mtime_before
    # The uav cell was re-run: its output directory exists again.
    uav_metrics_path = uav_cell_dir / "replication_metrics.parquet"
    assert uav_metrics_path.is_file()

    completed_after = read_completed(output_dir)
    assert completed_after == {static_cell.scenario_id, uav_cell.scenario_id}

    scenario_table = read_parquet(output_dir / "scenario_table.parquet")
    assert set(scenario_table["status"]) == {"completed"}


# ---------------------------------------------------------------------------
# Failure capture + recovery via a later resume
# ---------------------------------------------------------------------------


def test_failed_cell_recorded_and_recovered_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _tiny_manifest(tmp_path / "unused_default")
    output_dir = tmp_path / "exp"

    cells = generate_scenarios(manifest)
    target_id = next(c for c in cells if c.factor_levels["platform"] == "uav").scenario_id

    import forest_acoustics.experiments.runner as runner_mod

    real_run_simulation = runner_mod.run_simulation

    def flaky_run_simulation(cfg: Any, cell_output_dir: Any) -> Any:
        if Path(cell_output_dir).name == target_id:
            raise RuntimeError("injected failure for testing")
        return real_run_simulation(cfg, cell_output_dir)

    monkeypatch.setattr(runner_mod, "run_simulation", flaky_run_simulation)

    result_dir = run_experiment(manifest, output_dir=output_dir)

    # The batch completed despite the injected failure.
    assert result_dir == output_dir
    scenario_table = read_parquet(output_dir / "scenario_table.parquet")
    assert len(scenario_table) == 2
    statuses = dict(zip(scenario_table["scenario_id"], scenario_table["status"], strict=True))
    assert statuses[target_id] == "failed"
    assert set(statuses.values()) == {"completed", "failed"}

    failures = read_parquet(output_dir / "failures.parquet")
    assert list(failures["scenario_id"]) == [target_id]
    assert "RuntimeError" in failures["error"].iloc[0]
    assert "injected failure for testing" in failures["error"].iloc[0]

    completed = read_completed(output_dir)
    assert target_id not in completed

    # A later resume, with the injected failure removed, retries and
    # completes the failed cell.
    monkeypatch.setattr(runner_mod, "run_simulation", real_run_simulation)
    run_experiment(manifest, output_dir=output_dir, resume=True)

    completed_after = read_completed(output_dir)
    assert target_id in completed_after

    failures_after = read_parquet(output_dir / "failures.parquet")
    assert failures_after.empty

    scenario_table_after = read_parquet(output_dir / "scenario_table.parquet")
    assert set(scenario_table_after["status"]) == {"completed"}

    target_metrics = output_dir / "cells" / target_id / "replication_metrics.parquet"
    assert target_metrics.is_file()


def test_interrupted_first_pass_is_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch killed mid-pass must leave behind a usable resolved_manifest.yaml.

    `resolved_manifest.yaml` is the only record `resume` can rebuild the
    scenario matrix from. Writing it after the cell loop stranded every
    completed cell of an interrupted first pass, so it is written up front;
    this pins that ordering against regression.
    """
    manifest = _tiny_manifest(tmp_path / "unused_default")
    output_dir = tmp_path / "exp"

    cells = generate_scenarios(manifest)
    first_id = cells[0].scenario_id
    killed_id = cells[1].scenario_id

    import forest_acoustics.experiments.runner as runner_mod

    real_run_simulation = runner_mod.run_simulation

    def killed_run_simulation(cfg: Any, cell_output_dir: Any) -> Any:
        # KeyboardInterrupt (a BaseException) models a SIGINT/reboot: unlike a
        # cell failure it is not caught, so it aborts the batch mid-loop.
        if Path(cell_output_dir).name == killed_id:
            raise KeyboardInterrupt
        return real_run_simulation(cfg, cell_output_dir)

    monkeypatch.setattr(runner_mod, "run_simulation", killed_run_simulation)

    with pytest.raises(KeyboardInterrupt):
        run_experiment(manifest, output_dir=output_dir)

    # The batch never reached its end-of-loop writes...
    assert not (output_dir / "scenario_table.parquet").exists()
    assert not (output_dir / "manifest.json").exists()
    # ...but the manifest needed to resume it is already on disk.
    resolved_path = output_dir / "resolved_manifest.yaml"
    assert resolved_path.is_file()

    # It round-trips to the same matrix, which is what makes resume coherent.
    reloaded = ExperimentManifest.from_yaml(resolved_path)
    assert {c.scenario_id for c in generate_scenarios(reloaded)} == {c.scenario_id for c in cells}

    # The cell that finished before the interrupt is checkpointed and is not
    # recomputed; the interrupted one is.
    assert read_completed(output_dir) == {first_id}

    monkeypatch.setattr(runner_mod, "run_simulation", real_run_simulation)
    run_experiment(reloaded, output_dir=output_dir, resume=True)

    assert read_completed(output_dir) == {first_id, killed_id}
    scenario_table = read_parquet(output_dir / "scenario_table.parquet")
    assert set(scenario_table["status"]) == {"completed"}
    assert (output_dir / "cells" / killed_id / "replication_metrics.parquet").is_file()


# ---------------------------------------------------------------------------
# Reproducibility: two independent fresh runs produce identical outputs
# ---------------------------------------------------------------------------


def test_reproducibility_two_fresh_runs_identical(tmp_path: Path) -> None:
    manifest_a = _tiny_manifest(tmp_path / "unused_default")
    manifest_b = _tiny_manifest(tmp_path / "unused_default")

    out_a = run_experiment(manifest_a, output_dir=tmp_path / "run_a")
    out_b = run_experiment(manifest_b, output_dir=tmp_path / "run_b")

    table_a = read_parquet(out_a / "scenario_table.parquet")
    table_b = read_parquet(out_b / "scenario_table.parquet")
    pd.testing.assert_frame_equal(table_a, table_b)

    for cell in generate_scenarios(manifest_a):
        frame_a = read_parquet(out_a / "cells" / cell.scenario_id / "replication_metrics.parquet")
        frame_b = read_parquet(out_b / "cells" / cell.scenario_id / "replication_metrics.parquet")
        pd.testing.assert_frame_equal(frame_a, frame_b)

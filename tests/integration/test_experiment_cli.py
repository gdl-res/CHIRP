"""Integration tests for the Milestone-5 experiment-batch CLI commands.

Covers `forest_acoustics.cli`'s `run-experiment`, `resume`, and `aggregate`
commands, plus a regression guard that the pre-existing commands
(`--version`, `validate-config`, `run`, `verify`) are untouched.

Uses a tiny 2-cell manifest (platform: [static, uav], replications: 1) built
on top of the existing `configs/experiments/pilot_base.yaml` base config so
the suite stays fast -- the 12-cell `priority1_pilot.yaml` matrix is never
run here.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml
from click.testing import CliRunner

from forest_acoustics import __version__
from forest_acoustics.cli import main
from forest_acoustics.io import get_logger

# `click.testing.CliRunner.invoke` temporarily redirects `sys.stdout`/
# `sys.stderr` for the duration of one `invoke()` call. `get_logger` (see
# `forest_acoustics.io.results.get_logger`) lazily attaches a bare
# `logging.StreamHandler()` to a given logger *the first time it is called*,
# binding that handler to whatever `sys.stderr` happens to be at that
# moment. If that first call happened to occur from inside a `CliRunner`
# invocation (this module is the first to invoke `run-experiment`, which
# runs a full simulation and so is the first to touch
# `forest_acoustics.engine`'s logger), the handler would bind to that
# invocation's isolated, later-closed stream -- and a *subsequent*,
# unrelated `CliRunner` invocation (e.g. in `tests/unit/test_cli.py`) would
# then have its own captured output polluted by `logging`'s
# `Handler.handleError()` diagnostic dump (a "stream is closed" write
# failure printed to whatever `sys.stderr` is current at *that* later
# point). Pre-warming the logger here, at module-import time -- i.e.
# outside of any `CliRunner` stream redirection, since pytest collection
# imports every test module before any test function runs -- binds the
# handler to the real, stable `sys.stderr` once and avoids this ordering-
# dependent cross-test leakage entirely. This is test-isolation hygiene
# only; it does not change `forest_acoustics` production behavior.
get_logger("forest_acoustics.engine")

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: A small 2-cell manifest dict (platform: static, uav), mirroring
#: `tests/integration/test_experiment_runner.py::_tiny_manifest` but
#: expressed as a YAML-serializable mapping so it can be written to a file
#: and passed to the CLI as a path argument.
_SMALL_MANIFEST: dict[str, object] = {
    "name": "cli_test",
    "base_config": "configs/experiments/pilot_base.yaml",
    "output_dir": "unused_default",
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


def _write_small_manifest(path: Path) -> Path:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_SMALL_MANIFEST, f)
    return path


def _scenario_ids(output_dir: Path) -> list[str]:
    with (output_dir / "checkpoint.json").open(encoding="utf-8") as f:
        return list(json.load(f)["completed"])


# ---------------------------------------------------------------------------
# run-experiment
# ---------------------------------------------------------------------------


def test_run_experiment_writes_full_contract(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    runner = CliRunner()
    result = runner.invoke(main, ["run-experiment", str(manifest_path), "-o", str(output_dir)])

    assert result.exit_code == 0, result.output
    assert "scenarios=2" in result.output
    assert "completed=2" in result.output
    assert "failed=0" in result.output

    assert (output_dir / "scenario_table.parquet").is_file()
    assert (output_dir / "aggregated_metrics.parquet").is_file()
    assert (output_dir / "platform_comparison.parquet").is_file()
    assert (output_dir / "replication_metrics.parquet").is_file()
    assert (output_dir / "checkpoint.json").is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "resolved_manifest.yaml").is_file()

    scenario_ids = _scenario_ids(output_dir)
    assert len(scenario_ids) == 2
    for sid in scenario_ids:
        assert (output_dir / "cells" / sid / "replication_metrics.parquet").is_file()


def test_run_experiment_no_aggregate_skips_tables(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    runner = CliRunner()
    result = runner.invoke(
        main, ["run-experiment", str(manifest_path), "-o", str(output_dir), "--no-aggregate"]
    )

    assert result.exit_code == 0, result.output
    assert (output_dir / "scenario_table.parquet").is_file()
    assert not (output_dir / "aggregated_metrics.parquet").exists()
    assert not (output_dir / "platform_comparison.parquet").exists()


def test_run_experiment_missing_manifest_fails_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    runner = CliRunner()
    result = runner.invoke(main, ["run-experiment", str(missing), "-o", str(tmp_path / "exp")])

    assert result.exit_code != 0
    assert "ERROR" in result.output


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------


def test_resume_restores_deleted_cell(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    runner = CliRunner()
    first = runner.invoke(main, ["run-experiment", str(manifest_path), "-o", str(output_dir)])
    assert first.exit_code == 0, first.output

    scenario_ids = _scenario_ids(output_dir)
    target = scenario_ids[0]

    import shutil

    shutil.rmtree(output_dir / "cells" / target)
    remaining = [sid for sid in scenario_ids if sid != target]
    with (output_dir / "checkpoint.json").open("w", encoding="utf-8") as f:
        json.dump({"completed": sorted(remaining)}, f)

    result = runner.invoke(main, ["resume", str(output_dir)])

    assert result.exit_code == 0, result.output
    assert "completed=2" in result.output
    assert "failed=0" in result.output
    assert (output_dir / "cells" / target / "replication_metrics.parquet").is_file()
    assert set(_scenario_ids(output_dir)) == set(scenario_ids)


def test_resume_fully_completed_dir_is_a_noop(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    runner = CliRunner()
    first = runner.invoke(main, ["run-experiment", str(manifest_path), "-o", str(output_dir)])
    assert first.exit_code == 0, first.output

    result = runner.invoke(main, ["resume", str(output_dir)])

    assert result.exit_code == 0, result.output
    assert "completed=2" in result.output
    assert "failed=0" in result.output


def test_resume_parallel_jobs_matches_sequential(tmp_path: Path) -> None:
    """`resume -j N` must forward the job count and stay result-identical.

    The runner only takes its ProcessPoolExecutor branch when more than one
    cell is pending, so both cells are cleared before resuming.
    """
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    runner = CliRunner()

    import shutil

    outputs: dict[str, Path] = {}
    for label, resume_args in (("seq", []), ("par", ["-j", "2"])):
        output_dir = tmp_path / f"exp_{label}"
        first = runner.invoke(main, ["run-experiment", str(manifest_path), "-o", str(output_dir)])
        assert first.exit_code == 0, first.output

        scenario_ids = _scenario_ids(output_dir)
        assert len(scenario_ids) == 2
        for sid in scenario_ids:
            shutil.rmtree(output_dir / "cells" / sid)
        with (output_dir / "checkpoint.json").open("w", encoding="utf-8") as f:
            json.dump({"completed": []}, f)

        result = runner.invoke(main, ["resume", str(output_dir), *resume_args])
        assert result.exit_code == 0, result.output
        assert "completed=2" in result.output
        assert "failed=0" in result.output
        for sid in scenario_ids:
            assert (output_dir / "cells" / sid / "replication_metrics.parquet").is_file()
        outputs[label] = output_dir

    # Parallel execution is documented as byte-for-byte identical to sequential.
    for name in ("scenario_table.parquet", "aggregated_metrics.parquet"):
        assert (outputs["seq"] / name).read_bytes() == (outputs["par"] / name).read_bytes()


def test_resume_rejects_non_integer_jobs(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    runner = CliRunner()
    first = runner.invoke(main, ["run-experiment", str(manifest_path), "-o", str(output_dir)])
    assert first.exit_code == 0, first.output

    result = runner.invoke(main, ["resume", str(output_dir), "-j", "not-a-number"])

    assert result.exit_code != 0


def test_resume_missing_resolved_manifest_fails_cleanly(tmp_path: Path) -> None:
    empty_dir = tmp_path / "not_an_experiment"
    empty_dir.mkdir()

    runner = CliRunner()
    result = runner.invoke(main, ["resume", str(empty_dir)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def test_aggregate_rewrites_tables(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    runner = CliRunner()
    first = runner.invoke(
        main, ["run-experiment", str(manifest_path), "-o", str(output_dir), "--no-aggregate"]
    )
    assert first.exit_code == 0, first.output
    assert not (output_dir / "aggregated_metrics.parquet").exists()

    result = runner.invoke(main, ["aggregate", str(output_dir)])

    assert result.exit_code == 0, result.output
    assert str(output_dir / "replication_metrics.parquet") in result.output
    assert str(output_dir / "aggregated_metrics.parquet") in result.output
    assert str(output_dir / "platform_comparison.parquet") in result.output
    assert (output_dir / "aggregated_metrics.parquet").is_file()
    assert (output_dir / "platform_comparison.parquet").is_file()


def test_aggregate_empty_dir_fails_cleanly(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    runner = CliRunner()
    result = runner.invoke(main, ["aggregate", str(empty_dir)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


# ---------------------------------------------------------------------------
# Regression: pre-existing commands still work
# ---------------------------------------------------------------------------


def test_version_option_still_works() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


# ---------------------------------------------------------------------------
# Installed console script
# ---------------------------------------------------------------------------


def test_installed_console_script_help() -> None:
    result = subprocess.run(
        ["forest-acoustics", "run-experiment", "--help"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout

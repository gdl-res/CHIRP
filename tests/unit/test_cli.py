"""Unit tests for the `forest_acoustics` command-line interface."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from forest_acoustics import __version__
from forest_acoustics.cli import main

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SMOKE_CONFIG = _REPO_ROOT / "configs" / "experiments" / "smoke.yaml"


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_version_option() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


def test_validate_config_smoke_scenario_succeeds() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["validate-config", str(_SMOKE_CONFIG)])

    assert result.exit_code == 0, result.output
    assert "OK" in result.output
    # One-line summary should surface the key scenario-selection fields.
    assert "priority=" in result.output
    assert "budget_type=" in result.output
    assert "replications=" in result.output


def test_validate_config_invalid_resolution_fails(tmp_path: Path) -> None:
    bad_config = _write(
        tmp_path / "bad_resolution.yaml",
        """
environment:
  resolution_m: 0
""",
    )
    runner = CliRunner()
    result = runner.invoke(main, ["validate-config", str(bad_config)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


def test_validate_config_invalid_budget_type_fails(tmp_path: Path) -> None:
    bad_config = _write(
        tmp_path / "bad_budget.yaml",
        """
experiment:
  budget_type: not_a_real_budget_type
""",
    )
    runner = CliRunner()
    result = runner.invoke(main, ["validate-config", str(bad_config)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


def test_validate_config_nonexistent_path_fails(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    runner = CliRunner()
    result = runner.invoke(main, ["validate-config", str(missing)])

    assert result.exit_code != 0
    assert "ERROR" in result.output


def test_run_smoke_scenario_writes_expected_artifacts(tmp_path: Path) -> None:
    output_dir = tmp_path / "run_output"
    runner = CliRunner()
    result = runner.invoke(main, ["run", str(_SMOKE_CONFIG), "-o", str(output_dir)])

    assert result.exit_code == 0, result.output
    printed_dir = Path(result.output.strip().splitlines()[-1])
    assert printed_dir.is_dir()
    assert (printed_dir / "manifest.json").is_file()
    assert (printed_dir / "replication_metrics.parquet").is_file()


def test_run_invalid_config_fails_cleanly(tmp_path: Path) -> None:
    bad_config = _write(
        tmp_path / "bad_resolution.yaml",
        """
environment:
  resolution_m: 0
""",
    )
    output_dir = tmp_path / "run_output"
    runner = CliRunner()
    result = runner.invoke(main, ["run", str(bad_config), "-o", str(output_dir)])

    assert result.exit_code != 0
    assert "ERROR" in result.output
    assert not output_dir.exists()


def test_verify_command_succeeds() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["verify"])

    assert result.exit_code == 0, result.output
    assert "VERIFY OK" in result.output


def test_verify_does_not_write_into_repo_results_dir() -> None:
    results_dir = _REPO_ROOT / "results"
    before = set(results_dir.iterdir()) if results_dir.is_dir() else set()

    runner = CliRunner()
    result = runner.invoke(main, ["verify"])

    after = set(results_dir.iterdir()) if results_dir.is_dir() else set()
    assert result.exit_code == 0
    assert after == before

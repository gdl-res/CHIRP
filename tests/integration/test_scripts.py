"""Integration tests for the Milestone-8 reproducibility/profiling scripts.

Covers `scripts/run_experiment.py`, `scripts/aggregate_results.py`, and
`scripts/profile_simulation.py` (imported directly from their file paths,
since `scripts/` is not a package), plus a static content check of
`scripts/reproduce_pilots.sh`.

Uses a tiny 2-cell manifest (platform: [static, uav], replications: 1) built
on top of `configs/experiments/pilot_base.yaml`, mirroring
`tests/integration/test_experiment_runner.py::_tiny_manifest`, so the suite
stays fast -- the 12/18/8-cell pilot manifests are never run here. All
outputs go under `tmp_path`; nothing is written to the repository's
`results/` directory.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import yaml

from forest_acoustics.experiments import run_experiment
from forest_acoustics.io import read_parquet

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"

#: A small 2-cell manifest dict (platform: static, uav), matching
#: `tests/integration/test_experiment_runner.py::_tiny_manifest` /
#: `tests/integration/test_experiment_cli.py::_SMALL_MANIFEST`.
_SMALL_MANIFEST: dict[str, object] = {
    "name": "scripts_test",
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


def _load_script_module(name: str) -> types.ModuleType:
    """Import `scripts/<name>.py` by file path (`scripts/` has no `__init__.py`)."""
    module_path = _SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_scripts_under_test.{name}", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


run_experiment_script = _load_script_module("run_experiment")
aggregate_results_script = _load_script_module("aggregate_results")
profile_simulation_script = _load_script_module("profile_simulation")


# ---------------------------------------------------------------------------
# run_experiment.py
# ---------------------------------------------------------------------------


def test_run_experiment_script_completes_and_aggregates(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    exit_code = run_experiment_script.main([str(manifest_path), "--output-dir", str(output_dir)])

    assert exit_code == 0
    assert (output_dir / "scenario_table.parquet").is_file()
    assert (output_dir / "replication_metrics.parquet").is_file()
    assert (output_dir / "aggregated_metrics.parquet").is_file()
    assert (output_dir / "platform_comparison.parquet").is_file()

    scenario_table = read_parquet(output_dir / "scenario_table.parquet")
    assert len(scenario_table) == 2
    assert set(scenario_table["status"]) == {"completed"}


def test_run_experiment_script_missing_manifest_fails_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"

    exit_code = run_experiment_script.main([str(missing), "--output-dir", str(tmp_path / "exp")])

    assert exit_code == 1
    assert not (tmp_path / "exp" / "scenario_table.parquet").exists()


# ---------------------------------------------------------------------------
# aggregate_results.py
# ---------------------------------------------------------------------------


def test_aggregate_results_script_writes_tables(tmp_path: Path) -> None:
    manifest_path = _write_small_manifest(tmp_path / "manifest.yaml")
    output_dir = tmp_path / "exp"

    from forest_acoustics.experiments import load_experiment_manifest

    manifest = load_experiment_manifest(manifest_path)
    # Use the library function directly (not the aggregating script) so the
    # experiment directory starts out *without* the aggregated tables --
    # exactly the state `aggregate_results.py` is meant to operate on.
    run_experiment(manifest, output_dir=output_dir)
    assert not (output_dir / "aggregated_metrics.parquet").exists()

    exit_code = aggregate_results_script.main([str(output_dir)])

    assert exit_code == 0
    assert (output_dir / "replication_metrics.parquet").is_file()
    assert (output_dir / "aggregated_metrics.parquet").is_file()
    assert (output_dir / "platform_comparison.parquet").is_file()


def test_aggregate_results_script_missing_dir_fails_cleanly(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    exit_code = aggregate_results_script.main([str(empty_dir)])

    assert exit_code == 1


# ---------------------------------------------------------------------------
# profile_simulation.py
# ---------------------------------------------------------------------------


def test_profile_simulation_script_smoke_scenario(tmp_path: Path) -> None:
    # Only the fast `smoke` scenario is profiled here to keep the test suite
    # fast; `static`/`uav`/`ugv` each take on the order of a second or more
    # (see docs/performance.md) and are exercised by the profiler manually,
    # not in this automated test.
    exit_code = profile_simulation_script.main(["--scenario", "smoke"])

    assert exit_code == 0


def test_profile_simulation_script_rejects_nonpositive_repeat() -> None:
    exit_code = profile_simulation_script.main(["--scenario", "smoke", "--repeat", "0"])

    assert exit_code == 1


def test_profile_simulation_never_writes_to_repo_results_dir() -> None:
    repo_results_dir = _REPO_ROOT / "results"
    before = set(repo_results_dir.iterdir()) if repo_results_dir.is_dir() else set()

    profile_simulation_script.main(["--scenario", "smoke"])

    after = set(repo_results_dir.iterdir()) if repo_results_dir.is_dir() else set()
    assert after == before


# ---------------------------------------------------------------------------
# reproduce_pilots.sh (static content check only -- not executed here)
# ---------------------------------------------------------------------------


def test_reproduce_pilots_script_exists_and_lists_pilot_manifests() -> None:
    script_path = _SCRIPTS_DIR / "reproduce_pilots.sh"
    assert script_path.is_file()

    content = script_path.read_text(encoding="utf-8")
    assert content.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in content

    for manifest_name in (
        "priority1_pilot.yaml",
        "priority2_disturbance.yaml",
        "priority3_ablation.yaml",
    ):
        assert manifest_name in content

    assert "run-experiment" in content
    assert "aggregate" in content


@pytest.mark.parametrize(
    "path",
    [
        _SCRIPTS_DIR / "run_experiment.py",
        _SCRIPTS_DIR / "aggregate_results.py",
        _SCRIPTS_DIR / "profile_simulation.py",
    ],
)
def test_script_has_main_entry_point(path: Path) -> None:
    content = path.read_text(encoding="utf-8")
    assert 'if __name__ == "__main__":' in content
    assert "raise SystemExit(main())" in content

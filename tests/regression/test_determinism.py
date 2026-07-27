"""Milestone-1 determinism regression tests.

Locks in the reproducibility contract documented in
:mod:`forest_acoustics.simulation.engine`: given an identical resolved
configuration, repeated runs of the Priority-0 smoke scenario must produce
content-identical ``replication_metrics.parquet`` and
``aggregated_metrics.parquet`` tables (independent of output directory),
while changing ``simulation.master_seed`` must change both the derived run
identifier and at least one numeric metric.

Also exercises ``scripts/verify_installation.py`` end-to-end via its
``run_checks()`` entry point, so a regression in the verification script
itself is caught by the ordinary test suite.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from forest_acoustics.config import RunConfig, load_config
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import make_run_id, run_simulation

SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"

#: Provenance columns whose values may legitimately differ between two
#: distinct configs (e.g. `seed`) or that are not "metric" columns at all.
_NON_METRIC_COLUMNS = frozenset(
    {
        "scenario_id",
        "replication_id",
        "seed",
        "platform",
        "policy",
        "budget_type",
        "simulator_version",
        "status",
    }
)


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    sort_cols = [c for c in ("platform", "replication_id") if c in frame.columns]
    if not sort_cols:
        return frame.reset_index(drop=True)
    return frame.sort_values(by=sort_cols, kind="stable").reset_index(drop=True)


def _with_master_seed(cfg: RunConfig, master_seed: int) -> RunConfig:
    return cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"master_seed": master_seed})}
    )


def test_repeated_runs_identical(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)

    dir_a = run_simulation(cfg, tmp_path / "a")
    dir_b = run_simulation(cfg, tmp_path / "b")

    for filename in ("replication_metrics.parquet", "aggregated_metrics.parquet"):
        frame_a = _sorted(read_parquet(dir_a / filename))
        frame_b = _sorted(read_parquet(dir_b / filename))
        assert frame_a.equals(frame_b), f"{filename} differs between repeated runs"

        numeric_cols = [
            c
            for c in frame_a.columns
            if c not in _NON_METRIC_COLUMNS and pd.api.types.is_numeric_dtype(frame_a[c])
        ]
        assert numeric_cols, f"{filename} has no numeric metric columns to compare"
        for col in numeric_cols:
            assert frame_a[col].equals(frame_b[col]), (
                f"{filename} column {col!r} differs between repeated runs"
            )

    assert make_run_id(cfg) == make_run_id(cfg)


def test_changed_seed_changes_output(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    other_cfg = _with_master_seed(cfg, cfg.simulation.master_seed + 1)
    assert cfg.simulation.master_seed != other_cfg.simulation.master_seed

    run_id_a = make_run_id(cfg)
    run_id_b = make_run_id(other_cfg)
    assert run_id_a != run_id_b

    dir_a = run_simulation(cfg, tmp_path / "a")
    dir_b = run_simulation(other_cfg, tmp_path / "b")

    frame_a = _sorted(read_parquet(dir_a / "replication_metrics.parquet"))
    frame_b = _sorted(read_parquet(dir_b / "replication_metrics.parquet"))

    numeric_cols = [
        c
        for c in frame_a.columns
        if c not in _NON_METRIC_COLUMNS and pd.api.types.is_numeric_dtype(frame_a[c])
    ]
    assert numeric_cols

    any_difference = False
    for col in numeric_cols:
        if not frame_a[col].equals(frame_b[col]):
            any_difference = True
            break
    assert any_difference, "changing master_seed produced identical numeric metrics"


@pytest.fixture(scope="module")
def verify_installation_module() -> object:
    """Import ``scripts/verify_installation.py`` by file path.

    The `scripts/` directory is not an installed package, so the module is
    loaded directly from its file location rather than via a normal
    `import` statement.
    """
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "verify_installation.py"
    spec = importlib.util.spec_from_file_location("verify_installation", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_verify_script_passes(verify_installation_module: object) -> None:
    run_checks = verify_installation_module.run_checks  # type: ignore[attr-defined]
    assert run_checks() == 0

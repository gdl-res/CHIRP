"""Unit tests for `forest_acoustics.experiments.ablation`.

Covers `factorial_effects` (2-level factorial main effects/interactions) on
a synthetic aggregated-metrics table with injected, exactly-recoverable
effects, `ablation_summary` (disk-reading wrapper) on a tiny
hand-built `aggregated_metrics.parquet`, and the Priority-3 ablation
manifest (`configs/experiments/priority3_ablation.yaml`): 8-cell matrix
expansion plus a smoke run of one cell through `run_simulation`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from forest_acoustics.config import ExperimentManifest
from forest_acoustics.experiments import (
    ScenarioCell,
    ablation_summary,
    factorial_effects,
    generate_scenarios,
    load_experiment_manifest,
)
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import run_simulation

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ABLATION_MANIFEST_PATH = _REPO_ROOT / "configs" / "experiments" / "priority3_ablation.yaml"

# ---------------------------------------------------------------------------
# factorial_effects: synthetic injected-effect recovery
# ---------------------------------------------------------------------------

_LEVEL_MAP = {"A": {"lo": -1, "hi": 1}, "B": {"off": -1, "on": 1}}


def _synthetic_aggregated(base: float, platforms: tuple[str, ...] = ("uav", "ugv")) -> pd.DataFrame:
    """Build a full 2x2 factorial table per platform with an exact injected model.

    ``metric = base + 2*A_code + 3*B_code + 1*A_code*B_code``, with `base`
    offset by platform index so per-platform grouping is exercised (and
    would break the test if effects were pooled across platforms instead of
    computed within each).
    """
    a_levels = {"lo": -1, "hi": 1}
    b_levels = {"off": -1, "on": 1}
    rows = []
    for p_index, platform in enumerate(platforms):
        platform_base = base + 100.0 * p_index
        for a_name, a_code in a_levels.items():
            for b_name, b_code in b_levels.items():
                metric = platform_base + 2 * a_code + 3 * b_code + 1 * a_code * b_code
                rows.append(
                    {
                        "platform": platform,
                        "factor_A": a_name,
                        "factor_B": b_name,
                        "occupancy_rmse_mean": metric,
                    }
                )
    return pd.DataFrame(rows)


def test_factorial_effects_recovers_injected_main_effects_and_interaction() -> None:
    df = _synthetic_aggregated(base=10.0)
    effects = factorial_effects(df, ["A", "B"], "occupancy_rmse_mean", level_map=_LEVEL_MAP)

    assert set(effects["term"]) == {"A", "B", "A:B"}
    assert set(effects["platform"]) == {"uav", "ugv"}

    for platform in ("uav", "ugv"):
        sub = effects[effects["platform"] == platform].set_index("term")["effect"]
        # main effect = mean(metric | code=+1) - mean(metric | code=-1);
        # for an exact linear model in the coded regressors this equals
        # 2 * the injected coefficient (the coded range spans 2 units).
        assert sub["A"] == pytest.approx(2 * 2.0)
        assert sub["B"] == pytest.approx(2 * 3.0)
        assert sub["A:B"] == pytest.approx(2 * 1.0)


def test_factorial_effects_default_level_map_sorts_off_before_on() -> None:
    # No explicit level_map: "off" < "on" lexicographically -> off=-1, on=+1.
    df = pd.DataFrame(
        [
            {"platform": "uav", "factor_disturbance": "off", "occupancy_rmse_mean": 0.10},
            {"platform": "uav", "factor_disturbance": "on", "occupancy_rmse_mean": 0.30},
        ]
    )
    effects = factorial_effects(df, ["disturbance"], "occupancy_rmse_mean")
    row = effects[(effects["platform"] == "uav") & (effects["term"] == "disturbance")]
    assert len(row) == 1
    # effect = mean(on) - mean(off) = 0.30 - 0.10
    assert row["effect"].iloc[0] == pytest.approx(0.20)


def test_factorial_effects_missing_factor_column_raises() -> None:
    df = _synthetic_aggregated(base=10.0)
    with pytest.raises(KeyError, match="nonexistent"):
        factorial_effects(df, ["nonexistent"], "occupancy_rmse_mean")


def test_factorial_effects_missing_metric_column_raises() -> None:
    df = _synthetic_aggregated(base=10.0)
    with pytest.raises(KeyError, match="not_a_metric"):
        factorial_effects(df, ["A", "B"], "not_a_metric", level_map=_LEVEL_MAP)


def test_factorial_effects_rejects_factor_with_more_than_two_levels() -> None:
    df = pd.DataFrame(
        [
            {"platform": "uav", "factor_amplitude": "none", "occupancy_rmse_mean": 0.1},
            {"platform": "uav", "factor_amplitude": "moderate", "occupancy_rmse_mean": 0.2},
            {"platform": "uav", "factor_amplitude": "strong", "occupancy_rmse_mean": 0.3},
        ]
    )
    with pytest.raises(ValueError, match="2-level"):
        factorial_effects(df, ["amplitude"], "occupancy_rmse_mean")


# ---------------------------------------------------------------------------
# ablation_summary: disk-reading wrapper
# ---------------------------------------------------------------------------


def test_ablation_summary_reads_aggregated_metrics_parquet(tmp_path: Path) -> None:
    df = _synthetic_aggregated(base=5.0)
    df = df.rename(columns={"factor_A": "factor_disturbance", "factor_B": "factor_masking"})
    df["factor_disturbance"] = df["factor_disturbance"].map({"lo": "off", "hi": "on"})
    df["factor_masking"] = df["factor_masking"].map({"off": "off", "on": "on"})

    experiment_dir = tmp_path / "priority3_ablation"
    experiment_dir.mkdir()
    df.to_parquet(experiment_dir / "aggregated_metrics.parquet", index=False)

    effects = ablation_summary(experiment_dir)
    assert set(effects["term"]) == {"disturbance", "masking", "disturbance:masking"}
    assert set(effects["platform"]) == {"uav", "ugv"}


def test_ablation_summary_missing_experiment_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ablation_summary(tmp_path / "does_not_exist")


def test_ablation_summary_missing_metric_column_raises(tmp_path: Path) -> None:
    df = _synthetic_aggregated(base=5.0)
    df = df.rename(columns={"factor_A": "factor_disturbance", "factor_B": "factor_masking"})
    df = df.drop(columns=["occupancy_rmse_mean"])

    experiment_dir = tmp_path / "priority3_ablation"
    experiment_dir.mkdir()
    df.to_parquet(experiment_dir / "aggregated_metrics.parquet", index=False)

    with pytest.raises(KeyError, match="occupancy_rmse_mean"):
        ablation_summary(experiment_dir)


# ---------------------------------------------------------------------------
# Priority-3 ablation manifest: 8-cell matrix expansion + smoke run
# ---------------------------------------------------------------------------


def test_priority3_manifest_loads() -> None:
    manifest = load_experiment_manifest(_ABLATION_MANIFEST_PATH)
    assert manifest.name == "priority3_ablation"
    assert set(manifest.factors.keys()) == {"platform", "disturbance", "masking"}
    assert manifest.factors["platform"] == ["uav", "ugv"]
    assert manifest.factors["disturbance"] == ["on", "off"]
    assert manifest.factors["masking"] == ["on", "off"]


def test_generate_scenarios_returns_8_cells_for_priority3_ablation() -> None:
    manifest = ExperimentManifest.from_yaml(_ABLATION_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    assert len(cells) == 8
    assert all(isinstance(cell, ScenarioCell) for cell in cells)

    seen = {
        (
            cell.factor_levels["platform"],
            cell.factor_levels["disturbance"],
            cell.factor_levels["masking"],
        )
        for cell in cells
    }
    expected = {(p, d, m) for p in ("uav", "ugv") for d in ("on", "off") for m in ("on", "off")}
    assert seen == expected


def test_priority3_cells_have_independent_disturbance_and_masking_overrides() -> None:
    manifest = ExperimentManifest.from_yaml(_ABLATION_MANIFEST_PATH)
    cells = generate_scenarios(manifest)

    off_off = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "uav"
        and cell.factor_levels["disturbance"] == "off"
        and cell.factor_levels["masking"] == "off"
    )
    assert off_off.config.disturbance.enabled is False
    assert off_off.config.disturbance.behavioral_suppression is False
    assert off_off.config.disturbance.masking is False
    assert off_off.config.platforms.uav.enabled is True
    assert off_off.config.platforms.static.enabled is False
    assert off_off.config.platforms.ugv.enabled is False

    # disturbance=off but masking=on: the two factors are independent, so
    # this combination must be reachable with masking still true even
    # though behavioral disturbance is off.
    off_on = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "uav"
        and cell.factor_levels["disturbance"] == "off"
        and cell.factor_levels["masking"] == "on"
    )
    assert off_on.config.disturbance.enabled is False
    assert off_on.config.disturbance.behavioral_suppression is False
    assert off_on.config.disturbance.masking is True

    # disturbance=on but masking=off: the reverse independent combination.
    on_off = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "ugv"
        and cell.factor_levels["disturbance"] == "on"
        and cell.factor_levels["masking"] == "off"
    )
    assert on_off.config.disturbance.enabled is True
    assert on_off.config.disturbance.behavioral_suppression is True
    assert on_off.config.disturbance.suppression_amplitude == pytest.approx(0.7)
    assert on_off.config.disturbance.masking is False
    assert on_off.config.platforms.ugv.enabled is True


def test_one_priority3_ablation_cell_runs_via_run_simulation(tmp_path: Path) -> None:
    manifest = ExperimentManifest.from_yaml(_ABLATION_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    cell = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "uav"
        and cell.factor_levels["disturbance"] == "off"
        and cell.factor_levels["masking"] == "off"
    )

    output_dir = run_simulation(cell.config, tmp_path / "c")

    assert (output_dir / "replication_metrics.parquet").is_file()
    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert len(frame) > 0

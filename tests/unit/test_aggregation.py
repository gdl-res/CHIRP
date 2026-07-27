"""Unit tests for `forest_acoustics.experiments.aggregation`.

Builds a small synthetic experiment output directory (scenario table plus
per-cell `replication_metrics.parquet` files) directly with pandas, rather
than depending on the experiment runner (built in parallel), and checks the
collection, aggregation, and platform-comparison steps against hand-computed
expected values.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from forest_acoustics.experiments import (
    ECOLOGICAL_METRICS,
    aggregate_experiment,
    aggregate_metrics,
    collect_replication_metrics,
    platform_comparison,
)

_PROVENANCE = [
    "scenario_id",
    "replication_id",
    "seed",
    "platform",
    "policy",
    "budget_type",
    "simulator_version",
    "status",
]


def _write_experiment(output_dir: Path) -> None:
    """Two factor combinations (`traversability` in {low, high}) x two
    platforms (`static`, `uav`) = four scenarios. `uav` cells carry an extra
    `flight_time_s` operational column that `static` cells lack.
    """
    scenario_rows = [
        {
            "scenario_id": "s_static_low",
            "factor_traversability": "low",
            "platform": "static",
            "status": "ok",
        },
        {
            "scenario_id": "s_static_high",
            "factor_traversability": "high",
            "platform": "static",
            "status": "ok",
        },
        {
            "scenario_id": "s_uav_low",
            "factor_traversability": "low",
            "platform": "uav",
            "status": "ok",
        },
        {
            "scenario_id": "s_uav_high",
            "factor_traversability": "high",
            "platform": "uav",
            "status": "ok",
        },
    ]
    scenario_table = pd.DataFrame(scenario_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    scenario_table.to_parquet(output_dir / "scenario_table.parquet", index=False)

    cells_dir = output_dir / "cells"

    def _prov(scenario_id: str, replication_id: int, platform: str) -> dict:
        return {
            "scenario_id": scenario_id,
            "replication_id": replication_id,
            "seed": 1000 + replication_id,
            "platform": platform,
            "policy": "fixed_route",
            "budget_type": "equal_time",
            "simulator_version": "0.1.0",
            "status": "ok",
        }

    # s_static_low: richness_recall = [0.8, 1.0] -> mean 0.9, se computed by hand.
    static_low = pd.DataFrame(
        [
            {**_prov("s_static_low", 0, "static"), "richness_recall": 0.8, "occupancy_rmse": 0.2},
            {**_prov("s_static_low", 1, "static"), "richness_recall": 1.0, "occupancy_rmse": 0.1},
        ]
    )
    (cells_dir / "s_static_low").mkdir(parents=True, exist_ok=True)
    static_low.to_parquet(cells_dir / "s_static_low" / "replication_metrics.parquet", index=False)

    # s_static_high: single replication -> se must be exactly 0.
    static_high = pd.DataFrame(
        [
            {
                **_prov("s_static_high", 0, "static"),
                "richness_recall": 0.5,
                "occupancy_rmse": 0.3,
            },
        ]
    )
    (cells_dir / "s_static_high").mkdir(parents=True, exist_ok=True)
    static_high.to_parquet(cells_dir / "s_static_high" / "replication_metrics.parquet", index=False)

    # s_uav_low: uav wins on richness_recall for traversability=low.
    uav_low = pd.DataFrame(
        [
            {
                **_prov("s_uav_low", 0, "uav"),
                "richness_recall": 0.95,
                "occupancy_rmse": 0.05,
                "flight_time_s": 600.0,
            },
            {
                **_prov("s_uav_low", 1, "uav"),
                "richness_recall": 0.97,
                "occupancy_rmse": 0.07,
                "flight_time_s": 610.0,
            },
        ]
    )
    (cells_dir / "s_uav_low").mkdir(parents=True, exist_ok=True)
    uav_low.to_parquet(cells_dir / "s_uav_low" / "replication_metrics.parquet", index=False)

    # s_uav_high: static wins on richness_recall for traversability=high
    # (0.5 vs 0.4).
    uav_high = pd.DataFrame(
        [
            {
                **_prov("s_uav_high", 0, "uav"),
                "richness_recall": 0.4,
                "occupancy_rmse": 0.4,
                "flight_time_s": 500.0,
            },
        ]
    )
    (cells_dir / "s_uav_high").mkdir(parents=True, exist_ok=True)
    uav_high.to_parquet(cells_dir / "s_uav_high" / "replication_metrics.parquet", index=False)


@pytest.fixture
def experiment_dir(tmp_path: Path) -> Path:
    out = tmp_path / "exp"
    _write_experiment(out)
    return out


# ---------------------------------------------------------------------------
# ECOLOGICAL_METRICS
# ---------------------------------------------------------------------------


def test_ecological_metrics_contents() -> None:
    assert ECOLOGICAL_METRICS == [
        "occupancy_rmse",
        "richness_recall",
        "rare_species_detection_probability",
        "false_absence_rate",
        "vertical_guild_bias",
        "canopy_ground_detection_ratio",
        "habitat_effect_bias",
        "habitat_effect_sign_recovery",
        "n_detections",
    ]


# ---------------------------------------------------------------------------
# collect_replication_metrics
# ---------------------------------------------------------------------------


def test_collect_replication_metrics_unions_heterogeneous_columns(experiment_dir: Path) -> None:
    combined = collect_replication_metrics(experiment_dir)

    # union of columns: flight_time_s (uav-only) present, filled NaN for static rows.
    assert "flight_time_s" in combined.columns
    static_rows = combined[combined["platform"] == "static"]
    assert static_rows["flight_time_s"].isna().all()

    uav_rows = combined[combined["platform"] == "uav"]
    assert not uav_rows["flight_time_s"].isna().any()

    # factor column joined in from scenario_table.
    assert "factor_traversability" in combined.columns
    row = combined[combined["scenario_id"] == "s_static_low"].iloc[0]
    assert row["factor_traversability"] == "low"

    # deterministic sort by (scenario_id, replication_id).
    assert list(combined["scenario_id"]) == sorted(combined["scenario_id"])

    # written to disk.
    written = pd.read_parquet(experiment_dir / "replication_metrics.parquet")
    pd.testing.assert_frame_equal(written, combined)

    # total row count: 2 + 1 + 2 + 1 = 6.
    assert len(combined) == 6


def test_collect_replication_metrics_provenance_columns_present(experiment_dir: Path) -> None:
    combined = collect_replication_metrics(experiment_dir)
    for col in _PROVENANCE:
        assert col in combined.columns


# ---------------------------------------------------------------------------
# aggregate_metrics
# ---------------------------------------------------------------------------


def test_aggregate_metrics_mean_and_se(experiment_dir: Path) -> None:
    aggregated = aggregate_metrics(experiment_dir)

    row = aggregated[aggregated["scenario_id"] == "s_static_low"].iloc[0]
    # richness_recall = [0.8, 1.0] -> mean 0.9, std(ddof=1) = sqrt(0.02) approx.
    expected_mean = (0.8 + 1.0) / 2
    expected_std = pd.Series([0.8, 1.0]).std(ddof=1)
    expected_se = expected_std / math.sqrt(2)
    assert row["richness_recall_mean"] == pytest.approx(expected_mean)
    assert row["richness_recall_se"] == pytest.approx(expected_se)
    assert row["n_replications"] == 2


def test_aggregate_metrics_single_replication_se_is_zero(experiment_dir: Path) -> None:
    aggregated = aggregate_metrics(experiment_dir)
    row = aggregated[aggregated["scenario_id"] == "s_static_high"].iloc[0]
    assert row["n_replications"] == 1
    assert row["richness_recall_mean"] == pytest.approx(0.5)
    assert row["richness_recall_se"] == 0.0


def test_aggregate_metrics_written_and_sorted(experiment_dir: Path) -> None:
    aggregated = aggregate_metrics(experiment_dir)
    written = pd.read_parquet(experiment_dir / "aggregated_metrics.parquet")
    pd.testing.assert_frame_equal(written, aggregated)
    assert list(aggregated["scenario_id"]) == sorted(aggregated["scenario_id"])


# ---------------------------------------------------------------------------
# platform_comparison
# ---------------------------------------------------------------------------


def test_platform_comparison_best_platform_higher_is_better(experiment_dir: Path) -> None:
    comparison = platform_comparison(
        experiment_dir, primary_metric="richness_recall", higher_is_better=True
    )

    low_row = comparison[comparison["factor_traversability"] == "low"].iloc[0]
    # uav mean richness_recall = (0.95+0.97)/2 = 0.96 > static's 0.9.
    assert low_row["best_platform"] == "uav"
    assert low_row["best_value"] == pytest.approx(0.96)

    high_row = comparison[comparison["factor_traversability"] == "high"].iloc[0]
    # static: 0.5, uav: 0.4 -> static wins.
    assert high_row["best_platform"] == "static"
    assert high_row["best_value"] == pytest.approx(0.5)


def test_platform_comparison_tie_break_alphabetical(tmp_path: Path) -> None:
    out = tmp_path / "tie_exp"
    scenario_table = pd.DataFrame(
        [
            {"scenario_id": "s1", "factor_x": "a", "platform": "uav", "status": "ok"},
            {"scenario_id": "s2", "factor_x": "a", "platform": "static", "status": "ok"},
        ]
    )
    out.mkdir(parents=True, exist_ok=True)
    scenario_table.to_parquet(out / "scenario_table.parquet", index=False)
    cells_dir = out / "cells"
    for sid, platform in (("s1", "uav"), ("s2", "static")):
        (cells_dir / sid).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "scenario_id": sid,
                    "replication_id": 0,
                    "seed": 1,
                    "platform": platform,
                    "policy": "fixed_route",
                    "budget_type": "equal_time",
                    "simulator_version": "0.1.0",
                    "status": "ok",
                    "richness_recall": 0.7,
                }
            ]
        ).to_parquet(cells_dir / sid / "replication_metrics.parquet", index=False)

    comparison = platform_comparison(out, primary_metric="richness_recall", higher_is_better=True)
    row = comparison[comparison["factor_x"] == "a"].iloc[0]
    # tied at 0.7 -> alphabetically-first platform name wins ("static" < "uav").
    assert row["best_platform"] == "static"
    assert row["best_value"] == pytest.approx(0.7)


def test_platform_comparison_lower_is_better_for_error_metric(experiment_dir: Path) -> None:
    comparison = platform_comparison(
        experiment_dir, primary_metric="occupancy_rmse", higher_is_better=False
    )
    low_row = comparison[comparison["factor_traversability"] == "low"].iloc[0]
    # static occupancy_rmse mean = 0.15, uav mean = 0.06 -> uav has the lower (better) error.
    assert low_row["best_platform"] == "uav"
    assert low_row["best_value"] == pytest.approx(0.06)


def test_platform_comparison_excludes_factor_platform_column(tmp_path: Path) -> None:
    """If the manifest defines a `platform` factor, `factor_platform`
    duplicates the `platform` grouping column and must be excluded from the
    non-platform factor grouping used for comparison (otherwise every
    platform would land in its own singleton group).
    """
    out = tmp_path / "factor_platform_exp"
    scenario_table = pd.DataFrame(
        [
            {
                "scenario_id": "s1",
                "factor_platform": "static",
                "factor_traversability": "low",
                "platform": "static",
                "status": "ok",
            },
            {
                "scenario_id": "s2",
                "factor_platform": "uav",
                "factor_traversability": "low",
                "platform": "uav",
                "status": "ok",
            },
        ]
    )
    out.mkdir(parents=True, exist_ok=True)
    scenario_table.to_parquet(out / "scenario_table.parquet", index=False)
    cells_dir = out / "cells"
    for sid, platform, value in (("s1", "static", 0.6), ("s2", "uav", 0.9)):
        (cells_dir / sid).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "scenario_id": sid,
                    "replication_id": 0,
                    "seed": 1,
                    "platform": platform,
                    "policy": "fixed_route",
                    "budget_type": "equal_time",
                    "simulator_version": "0.1.0",
                    "status": "ok",
                    "richness_recall": value,
                }
            ]
        ).to_parquet(cells_dir / sid / "replication_metrics.parquet", index=False)

    comparison = platform_comparison(out, primary_metric="richness_recall", higher_is_better=True)
    assert "factor_platform" not in comparison.columns
    # single non-platform factor combination (traversability=low) -> one row
    # comparing both platforms.
    assert len(comparison) == 1
    row = comparison.iloc[0]
    assert row["best_platform"] == "uav"
    assert row["best_value"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# aggregate_experiment
# ---------------------------------------------------------------------------


def test_aggregate_experiment_writes_all_three_files_and_returns_dir(
    experiment_dir: Path,
) -> None:
    result = aggregate_experiment(experiment_dir, primary_metric="richness_recall")
    assert result == experiment_dir
    for name in (
        "replication_metrics.parquet",
        "aggregated_metrics.parquet",
        "platform_comparison.parquet",
    ):
        assert (experiment_dir / name).exists()

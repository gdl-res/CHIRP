"""Unit tests for `forest_acoustics.experiments.robustness`.

Covers `ranking_stability` (per-group winning-platform stability across a
structural/parameter perturbation) on a synthetic aggregated-metrics table
with one deliberately-stable and one deliberately-flipping group,
`stability_fraction` (headline robustness number), `robustness_summary`
(disk-reading wrapper) on a tiny hand-built `aggregated_metrics.parquet`,
and the Priority-5 robustness manifest
(`configs/experiments/priority5_robustness.yaml`): 12-cell matrix expansion
plus a smoke run of one cell through `run_simulation`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from forest_acoustics.config import ExperimentManifest
from forest_acoustics.experiments import (
    ScenarioCell,
    generate_scenarios,
    load_experiment_manifest,
    ranking_stability,
    robustness_summary,
    stability_fraction,
)
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import run_simulation

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ROBUSTNESS_MANIFEST_PATH = _REPO_ROOT / "configs" / "experiments" / "priority5_robustness.yaml"

# ---------------------------------------------------------------------------
# ranking_stability: synthetic stable-vs-flipping groups
# ---------------------------------------------------------------------------


def _synthetic_aggregated() -> pd.DataFrame:
    """Two groups (`factor_traversability` in {"high", "low"}), each with
    two platforms and two `factor_propagation` levels ("nominal",
    "misspecified"):

    - group "high": `static` wins `richness_recall_mean` at BOTH
      propagation levels -> stable.
    - group "low": `static` wins at "nominal" but `uav` wins at
      "misspecified" -> unstable (the winner flips).
    """
    rows = [
        # group "high": static always wins.
        {
            "platform": "static",
            "factor_traversability": "high",
            "factor_propagation": "nominal",
            "richness_recall_mean": 0.90,
        },
        {
            "platform": "uav",
            "factor_traversability": "high",
            "factor_propagation": "nominal",
            "richness_recall_mean": 0.70,
        },
        {
            "platform": "static",
            "factor_traversability": "high",
            "factor_propagation": "misspecified",
            "richness_recall_mean": 0.85,
        },
        {
            "platform": "uav",
            "factor_traversability": "high",
            "factor_propagation": "misspecified",
            "richness_recall_mean": 0.60,
        },
        # group "low": winner flips between propagation levels.
        {
            "platform": "static",
            "factor_traversability": "low",
            "factor_propagation": "nominal",
            "richness_recall_mean": 0.80,
        },
        {
            "platform": "uav",
            "factor_traversability": "low",
            "factor_propagation": "nominal",
            "richness_recall_mean": 0.75,
        },
        {
            "platform": "static",
            "factor_traversability": "low",
            "factor_propagation": "misspecified",
            "richness_recall_mean": 0.40,
        },
        {
            "platform": "uav",
            "factor_traversability": "low",
            "factor_propagation": "misspecified",
            "richness_recall_mean": 0.65,
        },
    ]
    return pd.DataFrame(rows)


def test_ranking_stability_flags_stable_and_flipping_groups() -> None:
    df = _synthetic_aggregated()
    result = ranking_stability(df, perturbation_factor="propagation")

    assert set(result.columns) >= {
        "factor_traversability",
        "winner_misspecified",
        "winner_nominal",
        "winners",
        "stable",
        "n_levels",
    }

    high = result[result["factor_traversability"] == "high"].iloc[0]
    assert high["winner_nominal"] == "static"
    assert high["winner_misspecified"] == "static"
    assert high["winners"] == ("static",)
    assert bool(high["stable"]) is True
    assert int(high["n_levels"]) == 2

    low = result[result["factor_traversability"] == "low"].iloc[0]
    assert low["winner_nominal"] == "static"
    assert low["winner_misspecified"] == "uav"
    assert low["winners"] == ("static", "uav")
    assert bool(low["stable"]) is False
    assert int(low["n_levels"]) == 2


def test_ranking_stability_higher_is_better_false_picks_minima() -> None:
    # Flip the sense of "better": now the platform with the SMALLEST value
    # wins. Reuse the "high" (stable) group's values -- uav has the smaller
    # value at both levels, so uav should win throughout under
    # higher_is_better=False.
    df = _synthetic_aggregated()
    high_only = df[df["factor_traversability"] == "high"].copy()
    result = ranking_stability(high_only, perturbation_factor="propagation", higher_is_better=False)
    row = result.iloc[0]
    assert row["winner_nominal"] == "uav"
    assert row["winner_misspecified"] == "uav"
    assert bool(row["stable"]) is True


def test_ranking_stability_ties_broken_alphabetically() -> None:
    df = pd.DataFrame(
        [
            {
                "platform": "uav",
                "factor_propagation": "nominal",
                "richness_recall_mean": 0.5,
            },
            {
                "platform": "static",
                "factor_propagation": "nominal",
                "richness_recall_mean": 0.5,
            },
        ]
    )
    result = ranking_stability(df, perturbation_factor="propagation", group_cols=[])
    assert result.iloc[0]["winner_nominal"] == "static"


def test_ranking_stability_missing_perturbation_column_raises() -> None:
    df = _synthetic_aggregated()
    with pytest.raises(KeyError, match="nonexistent"):
        ranking_stability(df, perturbation_factor="nonexistent")


def test_ranking_stability_missing_metric_column_raises() -> None:
    df = _synthetic_aggregated()
    with pytest.raises(KeyError, match="not_a_metric"):
        ranking_stability(df, perturbation_factor="propagation", primary_metric="not_a_metric")


# ---------------------------------------------------------------------------
# stability_fraction
# ---------------------------------------------------------------------------


def test_stability_fraction_on_crafted_stability_df() -> None:
    stability_df = pd.DataFrame(
        [
            {"stable": True},
            {"stable": True},
            {"stable": False},
            {"stable": True},
        ]
    )
    assert stability_fraction(stability_df) == pytest.approx(0.75)


def test_stability_fraction_all_stable_is_one() -> None:
    stability_df = pd.DataFrame([{"stable": True}, {"stable": True}])
    assert stability_fraction(stability_df) == pytest.approx(1.0)


def test_stability_fraction_missing_column_raises() -> None:
    with pytest.raises(KeyError, match="stable"):
        stability_fraction(pd.DataFrame([{"not_stable": True}]))


def test_stability_fraction_end_to_end_from_ranking_stability() -> None:
    df = _synthetic_aggregated()
    result = ranking_stability(df, perturbation_factor="propagation")
    # One stable ("high"), one unstable ("low") group -> 0.5.
    assert stability_fraction(result) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# robustness_summary: disk-reading wrapper
# ---------------------------------------------------------------------------


def test_robustness_summary_reads_aggregated_metrics_parquet(tmp_path: Path) -> None:
    df = _synthetic_aggregated()
    experiment_dir = tmp_path / "priority5_robustness"
    experiment_dir.mkdir()
    df.to_parquet(experiment_dir / "aggregated_metrics.parquet", index=False)

    result = robustness_summary(experiment_dir, perturbation_factor="propagation")
    assert stability_fraction(result) == pytest.approx(0.5)


def test_robustness_summary_missing_experiment_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        robustness_summary(tmp_path / "does_not_exist", perturbation_factor="propagation")


def test_robustness_summary_missing_perturbation_column_raises(tmp_path: Path) -> None:
    df = _synthetic_aggregated()
    experiment_dir = tmp_path / "priority5_robustness"
    experiment_dir.mkdir()
    df.to_parquet(experiment_dir / "aggregated_metrics.parquet", index=False)

    with pytest.raises(KeyError, match="nonexistent"):
        robustness_summary(experiment_dir, perturbation_factor="nonexistent")


def test_robustness_summary_missing_metric_column_raises(tmp_path: Path) -> None:
    df = _synthetic_aggregated()
    experiment_dir = tmp_path / "priority5_robustness"
    experiment_dir.mkdir()
    df.to_parquet(experiment_dir / "aggregated_metrics.parquet", index=False)

    with pytest.raises(KeyError, match="not_a_metric"):
        robustness_summary(
            experiment_dir, perturbation_factor="propagation", primary_metric="not_a_metric"
        )


# ---------------------------------------------------------------------------
# Priority-5 robustness manifest: 12-cell matrix expansion + smoke run
# ---------------------------------------------------------------------------


def test_priority5_manifest_loads() -> None:
    manifest = load_experiment_manifest(_ROBUSTNESS_MANIFEST_PATH)
    assert manifest.name == "priority5_robustness"
    assert set(manifest.factors.keys()) == {"platform", "propagation", "classifier"}
    assert manifest.factors["platform"] == ["static", "uav", "ugv"]
    assert manifest.factors["propagation"] == ["nominal", "misspecified"]
    assert manifest.factors["classifier"] == ["perfect", "imperfect"]


def test_generate_scenarios_returns_12_cells_for_priority5_robustness() -> None:
    manifest = ExperimentManifest.from_yaml(_ROBUSTNESS_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    assert len(cells) == 12
    assert all(isinstance(cell, ScenarioCell) for cell in cells)

    seen = {
        (
            cell.factor_levels["platform"],
            cell.factor_levels["propagation"],
            cell.factor_levels["classifier"],
        )
        for cell in cells
    }
    expected = {
        (p, prop, clf)
        for p in ("static", "uav", "ugv")
        for prop in ("nominal", "misspecified")
        for clf in ("perfect", "imperfect")
    }
    assert seen == expected


def test_priority5_cells_have_expected_propagation_and_classifier_overrides() -> None:
    manifest = ExperimentManifest.from_yaml(_ROBUSTNESS_MANIFEST_PATH)
    cells = generate_scenarios(manifest)

    imperfect_cell = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "uav"
        and cell.factor_levels["propagation"] == "misspecified"
        and cell.factor_levels["classifier"] == "imperfect"
    )
    assert imperfect_cell.config.acoustics.classifier is not None
    assert imperfect_cell.config.acoustics.classifier.mode == "imperfect"
    assert imperfect_cell.config.acoustics.classifier.recall == pytest.approx(0.6)
    assert imperfect_cell.config.acoustics.classifier.confusion == pytest.approx(0.1)
    assert imperfect_cell.config.acoustics.veg_attenuation_db_per_m == pytest.approx(0.1)
    assert imperfect_cell.config.acoustics.stochastic_sd_db == pytest.approx(6.0)
    assert imperfect_cell.config.platforms.uav.enabled is True
    assert imperfect_cell.config.platforms.static.enabled is False
    assert imperfect_cell.config.platforms.ugv.enabled is False

    perfect_nominal_cell = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "static"
        and cell.factor_levels["propagation"] == "nominal"
        and cell.factor_levels["classifier"] == "perfect"
    )
    assert perfect_nominal_cell.config.acoustics.classifier is not None
    assert perfect_nominal_cell.config.acoustics.classifier.mode == "perfect"
    assert perfect_nominal_cell.config.acoustics.veg_attenuation_db_per_m == pytest.approx(0.02)
    assert perfect_nominal_cell.config.acoustics.stochastic_sd_db == pytest.approx(2.0)
    assert perfect_nominal_cell.config.platforms.static.enabled is True


def test_one_priority5_robustness_cell_runs_via_run_simulation(tmp_path: Path) -> None:
    manifest = ExperimentManifest.from_yaml(_ROBUSTNESS_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    cell = next(
        cell
        for cell in cells
        if cell.factor_levels["platform"] == "uav"
        and cell.factor_levels["propagation"] == "nominal"
        and cell.factor_levels["classifier"] == "perfect"
    )

    output_dir = run_simulation(cell.config, tmp_path / "c")

    assert (output_dir / "replication_metrics.parquet").is_file()
    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert len(frame) > 0

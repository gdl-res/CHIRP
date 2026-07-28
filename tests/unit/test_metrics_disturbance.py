"""Unit tests for `forest_acoustics.metrics.disturbance` (Milestone-6
disturbance-study analytics: analytic/simulated recovery curves, minimum
settling-time reports, and the ignoring-disturbance bias table) and for the
Priority-2 disturbance experiment manifest
(`configs/experiments/priority2_disturbance.yaml`).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forest_acoustics.experiments import generate_scenarios, load_experiment_manifest
from forest_acoustics.metrics.disturbance import (
    analytic_recovery_curve,
    ignoring_disturbance_bias,
    min_settling_report,
    recovery_curve_from_experiment,
)
from forest_acoustics.simulation import run_simulation

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "configs" / "experiments" / "priority2_disturbance.yaml"

# ---------------------------------------------------------------------------
# analytic_recovery_curve
# ---------------------------------------------------------------------------


def test_analytic_recovery_curve_increasing_and_bounded() -> None:
    settling_times = np.array([0.0, 100.0, 300.0, 1200.0, 10000.0])
    table = analytic_recovery_curve(
        amplitude=0.6, recovery_time_s=300.0, settling_times_s=settling_times
    )

    assert list(table.columns) == ["settling_time_s", "recovered_fraction"]
    assert np.allclose(table["settling_time_s"].to_numpy(), settling_times)

    fractions = table["recovered_fraction"].to_numpy()
    # Non-decreasing in settling time.
    assert np.all(np.diff(fractions) >= -1e-12)
    # Bounded in [1 - A, 1].
    assert np.all(fractions >= 1.0 - 0.6 - 1e-9)
    assert np.all(fractions <= 1.0 + 1e-9)
    # Instantaneous value at W=0 is exactly 1 - A.
    assert fractions[0] == pytest.approx(1.0 - 0.6)


def test_analytic_recovery_curve_zero_amplitude_is_always_full() -> None:
    settling_times = np.array([0.0, 50.0, 500.0])
    table = analytic_recovery_curve(
        amplitude=0.0, recovery_time_s=300.0, settling_times_s=settling_times
    )
    assert np.allclose(table["recovered_fraction"].to_numpy(), 1.0)


# ---------------------------------------------------------------------------
# recovery_curve_from_experiment
# ---------------------------------------------------------------------------


def _write_synthetic_aggregated(tmp_path: Path) -> Path:
    output_dir = tmp_path / "synthetic_experiment"
    output_dir.mkdir(parents=True)
    rows = []
    for amplitude in ("moderate", "strong"):
        for settling, frac in (("short", 0.3), ("medium", 0.7), ("long", 0.95)):
            bump = 0.0 if amplitude == "moderate" else -0.1
            rows.append(
                {
                    "scenario_id": f"{amplitude}_{settling}",
                    "platform": "ugv",
                    "factor_amplitude": amplitude,
                    "factor_settling": settling,
                    "effective_recording_fraction_mean": frac + bump,
                }
            )
    pd.DataFrame(rows).to_parquet(output_dir / "aggregated_metrics.parquet", index=False)
    return output_dir


def test_recovery_curve_from_experiment_returns_sorted_tidy_table(tmp_path: Path) -> None:
    output_dir = _write_synthetic_aggregated(tmp_path)
    result = recovery_curve_from_experiment(output_dir)

    assert set(result.columns) == {
        "factor_amplitude",
        "factor_settling",
        "effective_recording_fraction_mean",
    }
    assert len(result) == 6

    # Sorted by [factor_amplitude, factor_settling] lexicographically: within
    # each amplitude group, rows are sorted by the (lexicographic)
    # settling-level label.
    for _, group in result.groupby("factor_amplitude"):
        labels = group["factor_settling"].tolist()
        assert labels == sorted(labels)

    moderate_short = result[
        (result["factor_amplitude"] == "moderate") & (result["factor_settling"] == "short")
    ]
    assert moderate_short["effective_recording_fraction_mean"].iloc[0] == pytest.approx(0.3)


def test_recovery_curve_from_experiment_missing_column_raises(tmp_path: Path) -> None:
    output_dir = _write_synthetic_aggregated(tmp_path)
    with pytest.raises(KeyError):
        recovery_curve_from_experiment(output_dir, settling_factor="factor_does_not_exist")
    with pytest.raises(KeyError):
        recovery_curve_from_experiment(output_dir, metric="metric_does_not_exist_mean")


# ---------------------------------------------------------------------------
# min_settling_report
# ---------------------------------------------------------------------------


def test_min_settling_report_higher_target_needs_more_settling() -> None:
    report = min_settling_report(amplitude=0.7, recovery_time_s=300.0, targets=(0.8, 0.95))
    assert set(report.keys()) == {0.8, 0.95}
    assert report[0.95] >= report[0.8]
    assert report[0.8] >= 0.0
    assert report[0.95] >= 0.0


def test_min_settling_report_default_targets() -> None:
    report = min_settling_report(amplitude=0.5, recovery_time_s=600.0)
    assert set(report.keys()) == {0.8, 0.95}


# ---------------------------------------------------------------------------
# ignoring_disturbance_bias
# ---------------------------------------------------------------------------


def test_ignoring_disturbance_bias_computes_on_minus_off() -> None:
    aggregated = pd.DataFrame(
        [
            {"factor_disturbance": "on", "factor_platform": "ugv", "occupancy_rmse_mean": 0.30},
            {"factor_disturbance": "off", "factor_platform": "ugv", "occupancy_rmse_mean": 0.20},
            {"factor_disturbance": "on", "factor_platform": "uav", "occupancy_rmse_mean": 0.50},
            {"factor_disturbance": "off", "factor_platform": "uav", "occupancy_rmse_mean": 0.45},
        ]
    )
    result = ignoring_disturbance_bias(aggregated, group_cols=["factor_platform"])

    ugv_row = result[result["factor_platform"] == "ugv"].iloc[0]
    assert ugv_row["on"] == pytest.approx(0.30)
    assert ugv_row["off"] == pytest.approx(0.20)
    assert ugv_row["bias"] == pytest.approx(0.10)

    uav_row = result[result["factor_platform"] == "uav"].iloc[0]
    assert uav_row["bias"] == pytest.approx(0.05)


def test_ignoring_disturbance_bias_missing_group_is_nan() -> None:
    aggregated = pd.DataFrame(
        [
            {"factor_disturbance": "on", "factor_platform": "ugv", "occupancy_rmse_mean": 0.30},
            # No "off" row for ugv at all.
            {"factor_disturbance": "on", "factor_platform": "uav", "occupancy_rmse_mean": 0.50},
            {"factor_disturbance": "off", "factor_platform": "uav", "occupancy_rmse_mean": 0.45},
        ]
    )
    result = ignoring_disturbance_bias(aggregated, group_cols=["factor_platform"])
    ugv_row = result[result["factor_platform"] == "ugv"].iloc[0]
    assert pd.isna(ugv_row["off"])
    assert pd.isna(ugv_row["bias"])


def test_ignoring_disturbance_bias_missing_columns_raise() -> None:
    aggregated = pd.DataFrame([{"factor_disturbance": "on", "occupancy_rmse_mean": 0.3}])
    with pytest.raises(KeyError):
        ignoring_disturbance_bias(aggregated, metric="no_such_metric")
    with pytest.raises(KeyError):
        ignoring_disturbance_bias(aggregated, factor="no_such_factor")


# ---------------------------------------------------------------------------
# Priority-2 disturbance manifest
# ---------------------------------------------------------------------------


def test_priority2_manifest_yields_18_ugv_cells() -> None:
    manifest = load_experiment_manifest(MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    assert len(cells) == 18

    expected_config_by_settling = {
        "short": "configs/platforms/ugv_settle_short.yaml",
        "medium": "configs/platforms/ugv_settle_medium.yaml",
        "long": "configs/platforms/ugv_settle_long.yaml",
    }
    expected_amplitude = {"none": 0.0, "moderate": 0.5, "strong": 0.9}
    expected_recovery = {"fast": 300.0, "slow": 1200.0}

    seen_combinations = set()
    for cell in cells:
        levels = cell.factor_levels
        assert set(levels.keys()) == {"settling", "amplitude", "recovery"}
        seen_combinations.add((levels["settling"], levels["amplitude"], levels["recovery"]))

        cfg = cell.config
        assert cfg.platforms.ugv.enabled is True
        assert cfg.platforms.static.enabled is False
        assert cfg.platforms.uav.enabled is False
        assert cfg.platforms.ugv.config == expected_config_by_settling[levels["settling"]]
        assert cfg.disturbance.enabled is True
        assert cfg.disturbance.behavioral_suppression is True
        assert cfg.disturbance.suppression_amplitude == pytest.approx(
            expected_amplitude[levels["amplitude"]]
        )
        assert cfg.disturbance.recovery_time_s == pytest.approx(
            expected_recovery[levels["recovery"]]
        )

    assert len(seen_combinations) == 18


def test_priority2_manifest_cell_smoke_runs() -> None:
    manifest = load_experiment_manifest(MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    cell = cells[0]

    tmp_dir = Path(tempfile.mkdtemp(prefix="priority2_smoke_"))
    try:
        output_dir = run_simulation(cell.config, tmp_dir / cell.scenario_id)
        replication_metrics_path = output_dir / "replication_metrics.parquet"
        assert replication_metrics_path.exists()
        replication_metrics = pd.read_parquet(replication_metrics_path)
        assert (replication_metrics["platform"] == "ugv").all()
        assert (replication_metrics["status"] == "completed").all()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

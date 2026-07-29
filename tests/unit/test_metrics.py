"""Unit tests for `forest_acoustics.metrics.ecological` and
`forest_acoustics.metrics.operational`.
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.metrics.ecological import (
    canopy_ground_detection_ratio,
    compute_ecological_metrics,
    false_absence_rate,
    habitat_effect_recovery,
    occupancy_rmse,
    rare_species_detection_probability,
    vertical_guild_bias,
)
from forest_acoustics.metrics.operational import (
    area_coverage,
    compute_operational_metrics,
    detections_per_recorded_hour,
    sampling_evenness,
    sensor_hours,
    temporal_coverage,
)
from forest_acoustics.simulation.records import DetectionHistory

# ---------------------------------------------------------------------------
# ecological metrics
# ---------------------------------------------------------------------------


def test_occupancy_rmse_zero_when_equal() -> None:
    psi = np.array([[0.1, 0.9], [0.5, 0.3]])
    assert occupancy_rmse(psi, psi) == 0.0


def test_occupancy_rmse_positive_otherwise() -> None:
    psi_hat = np.array([[0.1, 0.9], [0.5, 0.3]])
    psi_true = np.array([[0.2, 0.8], [0.5, 0.3]])
    rmse = occupancy_rmse(psi_hat, psi_true)
    assert rmse > 0.0
    expected = np.sqrt(np.mean((psi_hat - psi_true) ** 2))
    assert rmse == expected


def test_rare_species_detection_probability_known_answer() -> None:
    # 3 species x 2 sites x 2 occasions.
    y = np.zeros((3, 2, 2), dtype=np.int64)
    y[0, 1, 0] = 1  # species 0 (rare): detected
    # species 1 (rare): never detected
    y[2, 0, 0] = 1  # species 2 (not rare): detected (should not count)
    rare_mask = np.array([True, True, False])
    assert rare_species_detection_probability(y, rare_mask) == 0.5


def test_rare_species_detection_probability_no_rare_species_guard() -> None:
    y = np.ones((2, 2, 2), dtype=np.int64)
    rare_mask = np.array([False, False])
    assert rare_species_detection_probability(y, rare_mask) == 0.0


def test_false_absence_rate_known_answer() -> None:
    # species x site occupancy: 3 occupied cells total.
    z_true = np.array([[True, True], [False, True]])
    y = np.zeros((2, 2, 2), dtype=np.int64)
    y[0, 0, 0] = 1  # species0/site0: occupied + detected
    # species0/site1: occupied but never detected -> false absence
    y[1, 1, 0] = 1  # species1/site1: occupied + detected
    assert false_absence_rate(y, z_true) == 1.0 / 3.0


def test_false_absence_rate_no_occupied_cells_guard() -> None:
    z_true = np.zeros((2, 2), dtype=bool)
    y = np.zeros((2, 2, 2), dtype=np.int64)
    assert false_absence_rate(y, z_true) == 0.0


def test_canopy_ground_detection_ratio_known_answer() -> None:
    guild_vertical_mean_m = np.array([15.0, 5.0])
    y = np.zeros((2, 2, 3), dtype=np.int64)
    y[0] = 1  # high guild: 2 sites * 3 occasions = 6 detections
    y[1, 0, :] = 1  # low guild: 3 detections
    ratio = canopy_ground_detection_ratio(y, guild_vertical_mean_m, split_m=10.0)
    assert ratio == 2.0


def test_canopy_ground_detection_ratio_zero_low_guard() -> None:
    guild_vertical_mean_m = np.array([15.0, 5.0])
    y = np.zeros((2, 2, 3), dtype=np.int64)
    y[0, 0, 0] = 1  # only a high-guild detection
    assert canopy_ground_detection_ratio(y, guild_vertical_mean_m, split_m=10.0) == float("inf")

    y_empty = np.zeros((2, 2, 3), dtype=np.int64)
    assert canopy_ground_detection_ratio(y_empty, guild_vertical_mean_m, split_m=10.0) == 0.0


def test_vertical_guild_bias_sign_sensible() -> None:
    guild_vertical_mean_m = np.array([15.0, 5.0])
    # True occupancy: high and low guilds equally common (ratio 1.0).
    z_true = np.array([[True, True], [True, True]])
    # Observed detections: high guild over-detected relative to low guild.
    y = np.zeros((2, 2, 3), dtype=np.int64)
    y[0] = 1  # 6 high-guild detections
    y[1, 0, 0] = 1  # 1 low-guild detection
    bias = vertical_guild_bias(y, z_true, guild_vertical_mean_m, split_m=10.0)
    # observed ratio (6.0) - true ratio (1.0) should be positive: canopy
    # over-represented in detections relative to true occupancy.
    assert bias > 0.0
    assert bias == 6.0 - 1.0


def test_habitat_effect_recovery_known_answer() -> None:
    estimated = np.array([1.0, -1.0, 2.0])
    true = np.array([1.0, 1.0, 2.0])
    result = habitat_effect_recovery(estimated, true)
    assert set(result.keys()) == {"bias", "rmse", "sign_recovery_rate"}
    np.testing.assert_allclose(result["bias"], -2.0 / 3.0)
    np.testing.assert_allclose(result["rmse"], np.sqrt(4.0 / 3.0))
    np.testing.assert_allclose(result["sign_recovery_rate"], 2.0 / 3.0)


def test_compute_ecological_metrics_aggregator_keys_and_values() -> None:
    y = np.zeros((2, 2, 3), dtype=np.int64)
    y[0] = 1
    y[1, 0, 0] = 1
    z_true = np.array([[True, True], [True, True]])
    history = DetectionHistory(
        y=y,
        species_ids=["high_sp", "low_sp"],
        site_id=np.arange(2, dtype=np.int64),
        occasion_time_s=np.arange(3, dtype=np.float64),
        z_true=z_true,
        site_habitat_covariate=np.array([-1.0, 1.0]),
        guild_vertical_mean_m=np.array([15.0, 5.0]),
    )
    psi_hat_sj = np.array([[0.9, 0.9], [0.5, 0.5]])
    psi_true_sj = np.array([[1.0, 1.0], [1.0, 1.0]])
    estimated_habitat_coef = np.array([1.0, -1.0])
    true_habitat_coef = np.array([1.0, 1.0])
    rare_mask = np.array([False, True])

    result = compute_ecological_metrics(
        history,
        psi_hat_sj,
        psi_true_sj,
        estimated_habitat_coef,
        true_habitat_coef,
        rare_mask,
        split_m=10.0,
    )
    expected_keys = {
        "observed_richness",
        "true_richness",
        "richness_recall",
        "occupancy_rmse",
        "rare_species_detection_probability",
        "false_absence_rate",
        "canopy_ground_detection_ratio",
        "vertical_guild_bias",
        "habitat_effect_bias",
        "habitat_effect_sign_recovery",
        "occupancy_map_rmse",
    }
    assert set(result.keys()) == expected_keys
    assert result["observed_richness"] == 2.0
    assert result["true_richness"] == 2.0
    assert result["richness_recall"] == 1.0
    assert result["rare_species_detection_probability"] == 1.0  # low_sp is rare and detected


# ---------------------------------------------------------------------------
# operational metrics
# ---------------------------------------------------------------------------


def test_temporal_coverage_arithmetic_and_clipping() -> None:
    assert temporal_coverage(500.0, 1000.0) == 0.5
    assert temporal_coverage(1500.0, 1000.0) == 1.0  # clipped
    assert temporal_coverage(-100.0, 1000.0) == 0.0  # clipped
    assert temporal_coverage(500.0, 0.0) == 0.0  # div0 guard


def test_area_coverage_arithmetic_and_clipping() -> None:
    result = area_coverage(n_sites=2, detection_radius_m=10.0, area_m2=1000.0)
    expected = min(1.0, 2 * np.pi * 100.0 / 1000.0)
    np.testing.assert_allclose(result, expected)

    # Large footprint clips to 1.0.
    assert area_coverage(n_sites=100, detection_radius_m=50.0, area_m2=1000.0) == 1.0
    # Zero area guard.
    assert area_coverage(n_sites=2, detection_radius_m=10.0, area_m2=0.0) == 0.0


def test_sensor_hours_arithmetic() -> None:
    assert sensor_hours(n_sites=3, total_recording_time_s=3600.0) == 3.0
    assert sensor_hours(n_sites=0, total_recording_time_s=3600.0) == 0.0


def test_sampling_evenness_equal_counts_is_one() -> None:
    assert sampling_evenness(np.array([5.0, 5.0, 5.0, 5.0])) == 1.0


def test_sampling_evenness_single_site_is_one() -> None:
    assert sampling_evenness(np.array([7.0])) == 1.0


def test_sampling_evenness_all_zero_counts_guard() -> None:
    assert sampling_evenness(np.array([0.0, 0.0, 0.0])) == 0.0


def test_sampling_evenness_maximally_uneven_is_zero() -> None:
    result = sampling_evenness(np.array([10.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(result, 0.0, atol=1e-12)


def test_detections_per_recorded_hour_arithmetic_and_guard() -> None:
    assert detections_per_recorded_hour(10.0, 5.0) == 2.0
    assert detections_per_recorded_hour(10.0, 0.0) == 0.0


def test_compute_operational_metrics_aggregator() -> None:
    visit_counts = np.array([2.0, 2.0, 2.0])
    result = compute_operational_metrics(
        total_recording_time_s=3600.0,
        survey_duration_s=7200.0,
        n_sites=3,
        detection_radius_m=20.0,
        area_m2=100000.0,
        visit_counts=visit_counts,
        n_detections=15.0,
    )
    expected_keys = {
        "temporal_coverage",
        "area_coverage",
        "sensor_hours",
        "sampling_evenness",
        "detections_per_recorded_hour",
    }
    assert set(result.keys()) == expected_keys
    assert result["temporal_coverage"] == 0.5
    assert result["sensor_hours"] == 3.0
    np.testing.assert_allclose(result["sampling_evenness"], 1.0)
    assert result["detections_per_recorded_hour"] == 5.0

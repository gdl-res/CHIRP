"""Unit tests for the shared domain-record dataclasses in
`forest_acoustics.simulation.records`.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.simulation.records import (
    CallSet,
    DetectionHistory,
    DetectionResult,
    SourcePopulation,
    StationLayout,
)

SPECIES_IDS = ["ground_frog", "understory_bird", "canopy_bird", "rare_canopy"]


def _make_call_set(n: int = 5) -> CallSet:
    return CallSet(
        species_index=np.array([0, 1, 2, 3, 0][:n], dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.linspace(0.0, 100.0, n),
        x_m=np.linspace(0.0, 10.0, n),
        y_m=np.linspace(0.0, 20.0, n),
        z_m=np.linspace(0.0, 5.0, n),
        level_db=np.full(n, 90.0),
        center_frequency_hz=np.full(n, 2000.0),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 0.3),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# CallSet
# ---------------------------------------------------------------------------


def test_call_set_len_and_n_calls() -> None:
    calls = _make_call_set(5)
    assert len(calls) == 5
    assert calls.n_calls == 5


def test_call_set_empty_constructor() -> None:
    calls = CallSet.empty(SPECIES_IDS)
    assert len(calls) == 0
    assert calls.n_calls == 0
    assert calls.species_ids == SPECIES_IDS


def test_call_set_select_filters_consistently() -> None:
    calls = _make_call_set(5)
    mask = calls.species_index == 0
    filtered = calls.select(mask)
    assert len(filtered) == int(mask.sum())
    assert np.all(filtered.species_index == 0)
    np.testing.assert_array_equal(filtered.source_id, calls.source_id[mask])
    np.testing.assert_array_equal(filtered.t_s, calls.t_s[mask])
    assert filtered.species_ids == calls.species_ids


def test_call_set_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        CallSet(
            species_index=np.array([0, 1]),
            source_id=np.array([0, 1, 2]),  # wrong length
            t_s=np.array([0.0, 1.0]),
            x_m=np.array([0.0, 1.0]),
            y_m=np.array([0.0, 1.0]),
            z_m=np.array([0.0, 1.0]),
            level_db=np.array([80.0, 80.0]),
            center_frequency_hz=np.array([1000.0, 1000.0]),
            bandwidth_hz=np.array([100.0, 100.0]),
            duration_s=np.array([0.2, 0.2]),
            species_ids=SPECIES_IDS,
        )


# ---------------------------------------------------------------------------
# SourcePopulation
# ---------------------------------------------------------------------------


def test_source_population_len() -> None:
    n = 4
    pop = SourcePopulation(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        site_id=np.zeros(n, dtype=np.int64),
        x_m=np.zeros(n),
        y_m=np.zeros(n),
        z_m=np.zeros(n),
        species_ids=SPECIES_IDS,
    )
    assert len(pop) == n


def test_source_population_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        SourcePopulation(
            species_index=np.zeros(3, dtype=np.int64),
            source_id=np.arange(4, dtype=np.int64),  # wrong length
            site_id=np.zeros(3, dtype=np.int64),
            x_m=np.zeros(3),
            y_m=np.zeros(3),
            z_m=np.zeros(3),
            species_ids=SPECIES_IDS,
        )


# ---------------------------------------------------------------------------
# DetectionResult
# ---------------------------------------------------------------------------


def test_detection_result_len_and_shapes() -> None:
    n = 5
    det = DetectionResult(
        received_level_db=np.full(n, 40.0),
        noise_db=np.full(n, 20.0),
        snr_db=np.full(n, 20.0),
        p_detect=np.full(n, 0.9),
        detected=np.ones(n, dtype=bool),
    )
    assert len(det) == n


def test_detection_result_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        DetectionResult(
            received_level_db=np.full(5, 40.0),
            noise_db=np.full(5, 20.0),
            snr_db=np.full(5, 20.0),
            p_detect=np.full(5, 0.9),
            detected=np.ones(3, dtype=bool),  # wrong length
        )


def test_detection_result_aligned_with_call_set() -> None:
    calls = _make_call_set(5)
    det = DetectionResult(
        received_level_db=np.full(len(calls), 40.0),
        noise_db=np.full(len(calls), 20.0),
        snr_db=np.full(len(calls), 20.0),
        p_detect=np.full(len(calls), 0.9),
        detected=np.ones(len(calls), dtype=bool),
    )
    assert len(det) == len(calls)


# ---------------------------------------------------------------------------
# StationLayout
# ---------------------------------------------------------------------------


def test_station_layout_len_and_n_sites() -> None:
    j = 6
    layout = StationLayout(
        site_id=np.arange(j, dtype=np.int64),
        x_m=np.linspace(0.0, 100.0, j),
        y_m=np.linspace(0.0, 100.0, j),
        z_m=np.full(j, 1.5),
        habitat_covariate=np.zeros(j),
    )
    assert len(layout) == j
    assert layout.n_sites == j


def test_station_layout_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        StationLayout(
            site_id=np.arange(3, dtype=np.int64),
            x_m=np.zeros(3),
            y_m=np.zeros(3),
            z_m=np.zeros(3),
            habitat_covariate=np.zeros(4),  # wrong length
        )


# ---------------------------------------------------------------------------
# DetectionHistory
# ---------------------------------------------------------------------------


def test_detection_history_shapes_and_properties() -> None:
    s, j, k = 4, 6, 3
    hist = DetectionHistory(
        y=np.zeros((s, j, k), dtype=np.int64),
        species_ids=SPECIES_IDS,
        site_id=np.arange(j, dtype=np.int64),
        occasion_time_s=np.linspace(0.0, 3600.0 * k, k),
        z_true=np.zeros((s, j), dtype=bool),
        site_habitat_covariate=np.zeros(j),
        guild_vertical_mean_m=np.array([0.2, 3.0, 22.0, 25.0]),
    )
    assert hist.n_species == s
    assert hist.n_sites == j
    assert hist.n_occasions == k


def test_detection_history_rejects_mismatched_species_ids_length() -> None:
    s, j, k = 4, 6, 3
    with pytest.raises(ValueError, match="species_ids"):
        DetectionHistory(
            y=np.zeros((s, j, k), dtype=np.int64),
            species_ids=SPECIES_IDS[:3],  # wrong length
            site_id=np.arange(j, dtype=np.int64),
            occasion_time_s=np.linspace(0.0, 3600.0 * k, k),
            z_true=np.zeros((s, j), dtype=bool),
            site_habitat_covariate=np.zeros(j),
            guild_vertical_mean_m=np.zeros(s),
        )


def test_detection_history_rejects_mismatched_site_id_shape() -> None:
    s, j, k = 4, 6, 3
    with pytest.raises(ValueError, match="site_id"):
        DetectionHistory(
            y=np.zeros((s, j, k), dtype=np.int64),
            species_ids=SPECIES_IDS,
            site_id=np.arange(j - 1, dtype=np.int64),  # wrong length
            occasion_time_s=np.linspace(0.0, 3600.0 * k, k),
            z_true=np.zeros((s, j), dtype=bool),
            site_habitat_covariate=np.zeros(j),
            guild_vertical_mean_m=np.zeros(s),
        )


def test_detection_history_rejects_mismatched_z_true_shape() -> None:
    s, j, k = 4, 6, 3
    with pytest.raises(ValueError, match="z_true"):
        DetectionHistory(
            y=np.zeros((s, j, k), dtype=np.int64),
            species_ids=SPECIES_IDS,
            site_id=np.arange(j, dtype=np.int64),
            occasion_time_s=np.linspace(0.0, 3600.0 * k, k),
            z_true=np.zeros((s, j - 1), dtype=bool),  # wrong shape
            site_habitat_covariate=np.zeros(j),
            guild_vertical_mean_m=np.zeros(s),
        )


def test_detection_history_rejects_non_3d_y() -> None:
    with pytest.raises(ValueError, match="shape"):
        DetectionHistory(
            y=np.zeros((4, 6)),  # missing occasion dimension
            species_ids=SPECIES_IDS,
            site_id=np.arange(6, dtype=np.int64),
            occasion_time_s=np.zeros(3),
            z_true=np.zeros((4, 6), dtype=bool),
            site_habitat_covariate=np.zeros(6),
            guild_vertical_mean_m=np.zeros(4),
        )

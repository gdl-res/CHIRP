"""Tests for the corrected detection-history construction (the J-axis rule).

The property that matters most: a detection is attributed to the *receiver's*
support cell, never the source's. That deliberately admits spatial spillover,
which is the occupancy inflation the legacy site-bound model hid by
construction (corrective plan section 7.6).
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.simulation.history import (
    build_detection_history,
    source_centred_recall,
    support_occupancy_rmse,
    support_richness_recall,
    vertical_stratum_counts,
)
from forest_acoustics.simulation.matching import match_indexed, match_reference
from forest_acoustics.simulation.pair_rng import PairRandom
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_latent_truth

from .test_matching import make_config, make_intervals


@pytest.fixture(scope="module")
def truth():
    cfg = make_config()
    return build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(0))


@pytest.fixture(scope="module")
def acoustics():
    return make_config().acoustics


@pytest.fixture()
def pair_rng() -> PairRandom:
    return PairRandom(SeedManager(8080).replication(0), "platform/static/sensor")


def guild_heights(truth) -> np.ndarray:
    return np.array(
        [
            float(truth.sources.z_m[truth.sources.species_index == s].mean())
            if np.any(truth.sources.species_index == s)
            else 0.0
            for s in range(len(truth.species_ids))
        ]
    )


# --------------------------------------------------------------------------
# The J-axis rule
# --------------------------------------------------------------------------


def test_history_axes_index_the_sampled_support_cells(truth, acoustics, pair_rng) -> None:
    site_ids = [2, 5, 9]
    intervals = make_intervals(
        [(100.0, 100.0, 1.5), (200.0, 200.0, 1.5), (300.0, 300.0, 1.5)],
        [(0.0, 3600.0)] * 3,
        site_ids=site_ids,
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    history = build_detection_history(
        table, truth, intervals, guild_vertical_mean_m=guild_heights(truth)
    )

    assert history.y.shape == (len(truth.species_ids), 3, 1)
    assert np.array_equal(history.site_id, np.array(site_ids))
    # z_true and the covariate are *slices* of the support, never redefined.
    assert np.array_equal(history.z_true, truth.z_true[:, site_ids])
    assert np.array_equal(
        history.site_habitat_covariate,
        truth.ecological_support.habitat_covariate[site_ids],
    )


def test_detection_is_attributed_to_the_receiver_cell_not_the_source_cell(
    truth, acoustics, pair_rng
) -> None:
    """Spatial spillover: y=1 at the receiver's cell even when z_true=0 there."""
    call = int(np.argmax(truth.calls.level_db))
    t = float(truth.calls.t_s[call])
    source_cell = int(truth.call_site_id[call])
    receiver_cell = (source_cell + 1) % truth.n_support_sites

    intervals = make_intervals(
        [(float(truth.calls.x_m[call]) + 1.0, float(truth.calls.y_m[call]), 1.5)],
        [(t - 0.5, t + 0.5)],
        site_ids=[receiver_cell],
    )
    table = match_reference(truth, intervals, acoustics, pair_rng)
    assert len(table) >= 1

    history = build_detection_history(
        table, truth, intervals, guild_vertical_mean_m=guild_heights(truth)
    )
    assert np.array_equal(history.site_id, np.array([receiver_cell]))

    if table.n_detections:
        species = int(table.species_index[np.asarray(table.detected, dtype=bool)][0])
        assert history.y[species, 0, 0] == 1
        # The history's z_true column is the *receiver's* cell, so a detection
        # here may legitimately contradict it.
        assert history.z_true.shape == (len(truth.species_ids), 1)


def test_occasion_axis_follows_the_interval_occasion_index(
    truth, acoustics, pair_rng
) -> None:
    intervals = make_intervals(
        [(200.0, 200.0, 1.5), (200.0, 200.0, 1.5)],
        [(0.0, 1200.0), (1800.0, 3000.0)],
        site_ids=[4, 4],
        occasions=[0, 1],
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    history = build_detection_history(
        table, truth, intervals, guild_vertical_mean_m=guild_heights(truth)
    )

    assert history.y.shape[1] == 1  # one sampled cell
    assert history.y.shape[2] == 2  # two occasions
    assert history.occasion_time_s[0] == 0.0
    assert history.occasion_time_s[1] == 1800.0


def test_history_is_binary_and_bounded(truth, acoustics, pair_rng) -> None:
    intervals = make_intervals(
        [(100.0, 100.0, 1.5), (300.0, 300.0, 1.5)], [(0.0, 3600.0)] * 2, site_ids=[1, 7]
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    history = build_detection_history(
        table, truth, intervals, guild_vertical_mean_m=guild_heights(truth)
    )
    assert set(np.unique(history.y).tolist()) <= {0, 1}


def test_empty_intervals_produce_an_empty_but_valid_history(truth) -> None:
    from forest_acoustics.simulation.matching import DetectionTable

    empty_intervals = make_intervals([], [])
    empty_table = DetectionTable(
        truth_id=truth.truth_id,
        call_index=np.empty(0, dtype=np.int64),
        source_id=np.empty(0, dtype=np.int64),
        source_site_id=np.empty(0, dtype=np.int64),
        species_index=np.empty(0, dtype=np.int64),
        receiver_id=np.empty(0, dtype=np.int64),
        interval_id=np.empty(0, dtype=np.int64),
        receiver_target_site_id=np.empty(0, dtype=np.int64),
        occasion_index=np.empty(0, dtype=np.int64),
        platform="static",
        t_s=np.empty(0, dtype=np.float64),
        received_level_db=np.empty(0, dtype=np.float64),
        noise_level_db=np.empty(0, dtype=np.float64),
        snr_db=np.empty(0, dtype=np.float64),
        p_detect=np.empty(0, dtype=np.float64),
        detected=np.empty(0, dtype=bool),
        species_ids=list(truth.species_ids),
    )
    history = build_detection_history(
        empty_table, truth, empty_intervals, guild_vertical_mean_m=guild_heights(truth)
    )
    assert history.y.shape == (len(truth.species_ids), 0, 1)
    assert history.site_id.size == 0


def test_two_receivers_on_one_cell_share_a_history_column(
    truth, acoustics, pair_rng
) -> None:
    """Receiver count and support-cell count are different things."""
    intervals = make_intervals(
        [(190.0, 200.0, 1.5), (210.0, 200.0, 1.5)],
        [(0.0, 3600.0)] * 2,
        site_ids=[6, 6],
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    history = build_detection_history(
        table, truth, intervals, guild_vertical_mean_m=guild_heights(truth)
    )
    assert len(np.unique(intervals.receiver_id)) == 2
    assert history.y.shape[1] == 1


# --------------------------------------------------------------------------
# Source-centred evaluation
# --------------------------------------------------------------------------


def test_source_centred_recall_is_bounded(truth, acoustics, pair_rng) -> None:
    intervals = make_intervals(
        [(200.0, 200.0, 1.5)], [(0.0, 3600.0)], site_ids=[5]
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    recall = source_centred_recall(table, truth)

    for key in ("call_recall", "source_recall", "species_recall"):
        assert 0.0 <= recall[key] <= 1.0, key
    assert recall["mean_receivers_per_detected_call"] >= 0.0


def test_mean_receivers_per_detected_call_exceeds_one_with_overlap(
    truth, acoustics, pair_rng
) -> None:
    """Direct evidence the multi-receiver geometry is doing something."""
    intervals = make_intervals(
        [(200.0, 200.0, 1.5), (205.0, 200.0, 1.5), (200.0, 205.0, 1.5)],
        [(0.0, 3600.0)] * 3,
        site_ids=[5, 5, 5],
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    recall = source_centred_recall(table, truth)
    assert recall["mean_receivers_per_detected_call"] > 1.0


def test_source_centred_recall_on_empty_table_is_zero(truth) -> None:
    from forest_acoustics.simulation.matching import DetectionTable

    empty = DetectionTable(
        truth_id=truth.truth_id,
        call_index=np.empty(0, dtype=np.int64),
        source_id=np.empty(0, dtype=np.int64),
        source_site_id=np.empty(0, dtype=np.int64),
        species_index=np.empty(0, dtype=np.int64),
        receiver_id=np.empty(0, dtype=np.int64),
        interval_id=np.empty(0, dtype=np.int64),
        receiver_target_site_id=np.empty(0, dtype=np.int64),
        occasion_index=np.empty(0, dtype=np.int64),
        platform="static",
        t_s=np.empty(0, dtype=np.float64),
        received_level_db=np.empty(0, dtype=np.float64),
        noise_level_db=np.empty(0, dtype=np.float64),
        snr_db=np.empty(0, dtype=np.float64),
        p_detect=np.empty(0, dtype=np.float64),
        detected=np.empty(0, dtype=bool),
        species_ids=list(truth.species_ids),
    )
    assert source_centred_recall(empty, truth)["call_recall"] == 0.0


# --------------------------------------------------------------------------
# Support-grid occupancy RMSE and vertical strata
# --------------------------------------------------------------------------


def test_support_occupancy_rmse_is_zero_for_a_perfect_prediction(truth) -> None:
    assert support_occupancy_rmse(truth.z_true.astype(float), truth) == 0.0


def test_support_occupancy_rmse_is_one_for_a_fully_inverted_prediction(truth) -> None:
    inverted = 1.0 - truth.z_true.astype(float)
    assert support_occupancy_rmse(inverted, truth) == pytest.approx(1.0)


def test_support_occupancy_rmse_rejects_a_mismatched_shape(truth) -> None:
    with pytest.raises(ValueError, match="support truth"):
        support_occupancy_rmse(np.zeros((2, 3)), truth)


def test_support_richness_recall_is_bounded_by_one(truth, acoustics, pair_rng) -> None:
    """Unlike `richness_recall`, whose denominator is the sampled subset.

    One receiver hears animals from well outside its own cell, so the numerator
    is landscape-scope; fixing the denominator to the landscape pool is what
    keeps the ratio in [0, 1] and comparable across platforms.
    """
    intervals = make_intervals([(200.0, 200.0, 1.5)], [(0.0, 3600.0)], site_ids=[5])
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    history = build_detection_history(
        table, truth, intervals, guild_vertical_mean_m=guild_heights(truth)
    )

    recall = support_richness_recall(history, truth)
    assert 0.0 <= recall <= 1.0

    n_present = int(np.count_nonzero(truth.z_true.max(axis=1) > 0))
    n_detected = int(np.count_nonzero(history.y.reshape(history.y.shape[0], -1).max(axis=1) > 0))
    assert recall == pytest.approx(n_detected / n_present)


def test_support_richness_recall_is_zero_when_no_site_was_sampled(truth) -> None:
    """An undeployable platform detected nothing; that is a score, not a crash.

    A UGV on a large, low-traversability landscape can reach no site at all, so
    `y` has a zero-length site axis. Reducing over it raises, which took out 12
    of 144 cells of the first corrected T1 run.
    """
    from forest_acoustics.simulation.records import DetectionHistory

    n_species = truth.z_true.shape[0]
    history = DetectionHistory(
        y=np.zeros((n_species, 0, 3), dtype=np.int64),
        species_ids=list(truth.species_ids),
        site_id=np.empty(0, dtype=np.int64),
        occasion_time_s=np.zeros(3),
        z_true=np.zeros((n_species, 0), dtype=np.int64),
        site_habitat_covariate=np.empty(0),
        guild_vertical_mean_m=np.zeros(n_species),
    )
    assert support_richness_recall(history, truth) == 0.0


def test_support_richness_recall_is_one_when_every_guild_is_detected(truth) -> None:
    from forest_acoustics.simulation.records import DetectionHistory

    n_species = truth.z_true.shape[0]
    history = DetectionHistory(
        y=np.ones((n_species, 2, 2), dtype=np.int64),
        species_ids=list(truth.species_ids),
        site_id=np.arange(2, dtype=np.int64),
        occasion_time_s=np.zeros(2),
        z_true=np.ones((n_species, 2), dtype=np.int64),
        site_habitat_covariate=np.zeros(2),
        guild_vertical_mean_m=np.zeros(n_species),
    )
    assert support_richness_recall(history, truth) == pytest.approx(1.0)


def test_vertical_stratum_counts_sum_to_total_detections(
    truth, acoustics, pair_rng
) -> None:
    intervals = make_intervals(
        [(200.0, 200.0, 1.5)], [(0.0, 3600.0)], site_ids=[5]
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    counts = vertical_stratum_counts(table, truth, (2.0, 10.0, 25.0))

    assert counts.size == 4
    assert int(counts.sum()) == table.n_detections


def test_vertical_stratum_counts_are_zero_without_detections(truth) -> None:
    from forest_acoustics.simulation.matching import DetectionTable

    empty = DetectionTable(
        truth_id=truth.truth_id,
        call_index=np.empty(0, dtype=np.int64),
        source_id=np.empty(0, dtype=np.int64),
        source_site_id=np.empty(0, dtype=np.int64),
        species_index=np.empty(0, dtype=np.int64),
        receiver_id=np.empty(0, dtype=np.int64),
        interval_id=np.empty(0, dtype=np.int64),
        receiver_target_site_id=np.empty(0, dtype=np.int64),
        occasion_index=np.empty(0, dtype=np.int64),
        platform="static",
        t_s=np.empty(0, dtype=np.float64),
        received_level_db=np.empty(0, dtype=np.float64),
        noise_level_db=np.empty(0, dtype=np.float64),
        snr_db=np.empty(0, dtype=np.float64),
        p_detect=np.empty(0, dtype=np.float64),
        detected=np.empty(0, dtype=bool),
        species_ids=list(truth.species_ids),
    )
    assert int(vertical_stratum_counts(empty, truth, (2.0, 10.0)).sum()) == 0

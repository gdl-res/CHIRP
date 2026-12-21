"""Gate 2: multi-receiver observation (corrective plan sections 4.2, 7).

The properties required before the corrected model can be trusted:

- one call can be detected by two simultaneous receivers;
- an inactive receiver never detects;
- a mobile receiver detects only inside its realized active window;
- the reference and optimized matchers agree *exactly*;
- pruning is result-preserving;
- source and receiver identities stay distinct.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.acoustics.range import conservative_max_range_m, required_snr_db
from forest_acoustics.config import SpeciesConfig
from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig, SensorCfg
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.matching import match_indexed, match_reference
from forest_acoustics.simulation.pair_rng import PairRandom
from forest_acoustics.simulation.records import ReceiverIntervals
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_latent_truth

SENSOR = SensorCfg(
    id="test_mic",
    self_noise_db=20.0,
    passband_low_hz=100.0,
    passband_high_hz=12000.0,
    mounting_height_m=1.5,
)


def make_config(**overrides: dict) -> RunConfig:
    base = {
        "simulation": {"duration_s": 3600, "replications": 1, "master_seed": 8080},
        "environment": {"width_m": 400, "height_m": 400, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            "static": {"enabled": True, "config": "configs/platforms/static_default.yaml"},
            "uav": {"enabled": False},
            "ugv": {"enabled": False},
        },
        "experiment": {"support": {"spacing_m": 100.0}},
    }
    merged = _deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    merged = _deep_merge(merged, overrides)
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


def make_intervals(
    positions: list[tuple[float, float, float]],
    windows: list[tuple[float, float]],
    *,
    site_ids: list[int] | None = None,
    recording: list[bool] | None = None,
    occasions: list[int] | None = None,
    platform: str = "static",
) -> ReceiverIntervals:
    """Build intervals directly, one receiver per position x window pair."""
    n = len(positions)
    assert len(windows) == n
    return ReceiverIntervals(
        receiver_id=np.arange(n, dtype=np.int64),
        interval_id=np.arange(n, dtype=np.int64),
        platform=platform,
        receiver_target_site_id=np.array(
            site_ids if site_ids is not None else list(range(n)), dtype=np.int64
        ),
        x_m=np.array([p[0] for p in positions], dtype=np.float64),
        y_m=np.array([p[1] for p in positions], dtype=np.float64),
        z_m=np.array([p[2] for p in positions], dtype=np.float64),
        active_start_s=np.array([w[0] for w in windows], dtype=np.float64),
        active_end_s=np.array([w[1] for w in windows], dtype=np.float64),
        occasion_index=np.array(
            occasions if occasions is not None else [0] * n, dtype=np.int64
        ),
        sensor_index=np.zeros(n, dtype=np.int64),
        sensors=[SENSOR],
        platform_mode=np.array([platform] * n, dtype=object),
        platform_noise_db=np.full(n, float("-inf"), dtype=np.float64),
        sensor_gain_db=np.zeros(n, dtype=np.float64),
        is_recording=np.array(
            recording if recording is not None else [True] * n, dtype=bool
        ),
    )


@pytest.fixture(scope="module")
def truth():
    cfg = make_config()
    return build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(0))


@pytest.fixture()
def pair_rng() -> PairRandom:
    return PairRandom(SeedManager(8080).replication(0), "platform/static/sensor")


@pytest.fixture(scope="module")
def acoustics():
    return make_config().acoustics


# --------------------------------------------------------------------------
# Multi-receiver behaviour
# --------------------------------------------------------------------------


def test_one_call_can_be_evaluated_by_two_simultaneous_receivers(
    truth, acoustics, pair_rng
) -> None:
    """The defining property the site-bound legacy model could not express."""
    call = 0
    t = float(truth.calls.t_s[call])
    x, y = float(truth.calls.x_m[call]), float(truth.calls.y_m[call])

    intervals = make_intervals(
        [(x + 5.0, y, 1.5), (x - 5.0, y, 1.5)],
        [(t - 1.0, t + 1.0), (t - 1.0, t + 1.0)],
    )
    table = match_reference(truth, intervals, acoustics, pair_rng)

    rows = table.call_index == call
    assert int(np.count_nonzero(rows)) == 2
    assert set(table.receiver_id[rows].tolist()) == {0, 1}


def test_a_call_is_offered_to_receivers_regardless_of_its_source_cell(
    truth, acoustics, pair_rng
) -> None:
    """Detection must not be gated on the source's own support cell."""
    call = 0
    t = float(truth.calls.t_s[call])
    source_cell = int(truth.call_site_id[call])
    other_cell = (source_cell + 1) % truth.n_support_sites

    intervals = make_intervals(
        [(float(truth.calls.x_m[call]) + 2.0, float(truth.calls.y_m[call]), 1.5)],
        [(t - 1.0, t + 1.0)],
        site_ids=[other_cell],
    )
    table = match_reference(truth, intervals, acoustics, pair_rng)

    assert len(table) >= 1
    assert int(table.receiver_target_site_id[0]) == other_cell
    assert int(table.source_site_id[0]) == source_cell
    assert table.receiver_target_site_id[0] != table.source_site_id[0]


def test_source_and_receiver_identities_stay_distinct(truth, acoustics, pair_rng) -> None:
    intervals = make_intervals(
        [(200.0, 200.0, 1.5)], [(0.0, float(truth.calls.t_s.max()) + 1.0)]
    )
    table = match_reference(truth, intervals, acoustics, pair_rng)
    assert len(table) > 0
    for field in ("source_id", "source_site_id", "receiver_id", "receiver_target_site_id"):
        assert hasattr(table, field)
    assert np.all(table.receiver_id == 0)
    assert len(np.unique(table.source_id)) > 1


# --------------------------------------------------------------------------
# Temporal gating
# --------------------------------------------------------------------------


def test_inactive_receivers_never_detect(truth, acoustics, pair_rng) -> None:
    """A window containing no calls yields no evaluated pairs at all."""
    intervals = make_intervals([(200.0, 200.0, 1.5)], [(-100.0, -50.0)])
    table = match_reference(truth, intervals, acoustics, pair_rng)
    assert len(table) == 0
    assert table.n_detections == 0


def test_receivers_detect_only_within_their_active_window(truth, acoustics, pair_rng) -> None:
    window = (1000.0, 1500.0)
    intervals = make_intervals([(200.0, 200.0, 1.5)], [window])
    table = match_reference(truth, intervals, acoustics, pair_rng)

    assert len(table) > 0
    assert np.all(table.t_s >= window[0])
    assert np.all(table.t_s < window[1])


def test_window_is_half_open(truth, acoustics, pair_rng) -> None:
    """A call exactly at active_end_s is excluded; exactly at start is included."""
    t = float(truth.calls.t_s[3])
    included = make_intervals([(200.0, 200.0, 1.5)], [(t, t + 1.0)])
    excluded = make_intervals([(200.0, 200.0, 1.5)], [(t - 1.0, t)])

    assert 3 in match_reference(truth, included, acoustics, pair_rng).call_index.tolist()
    assert 3 not in match_reference(truth, excluded, acoustics, pair_rng).call_index.tolist()


def test_presence_only_intervals_are_excluded_by_the_recording_filter() -> None:
    intervals = make_intervals(
        [(0.0, 0.0, 1.0), (10.0, 10.0, 1.0)],
        [(0.0, 100.0), (0.0, 100.0)],
        recording=[True, False],
    )
    assert len(intervals) == 2
    assert len(intervals.recording) == 1
    assert int(intervals.recording.receiver_id[0]) == 0


# --------------------------------------------------------------------------
# Reference vs optimized: exact agreement (the Gate 2 assertion)
# --------------------------------------------------------------------------


def _assert_tables_identical(a, b) -> None:
    assert len(a) == len(b)
    assert a.truth_id == b.truth_id
    for field in (
        "call_index",
        "source_id",
        "source_site_id",
        "species_index",
        "receiver_id",
        "interval_id",
        "receiver_target_site_id",
        "occasion_index",
    ):
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
    for field in ("t_s", "received_level_db", "noise_level_db", "snr_db", "p_detect"):
        assert np.array_equal(getattr(a, field), getattr(b, field)), field
    assert np.array_equal(a.detected, b.detected)


def test_reference_and_indexed_agree_exactly(truth, acoustics, pair_rng) -> None:
    rng = np.random.default_rng(0)
    positions = [
        (float(rng.uniform(0, 400)), float(rng.uniform(0, 400)), 1.5) for _ in range(12)
    ]
    starts = rng.uniform(0, 3000, size=12)
    windows = [(float(s), float(s + 400.0)) for s in starts]
    intervals = make_intervals(positions, windows)

    reference = match_reference(truth, intervals, acoustics, pair_rng)
    indexed = match_indexed(truth, intervals, acoustics, pair_rng)

    assert len(reference) > 0, "test scenario produced no pairs"
    _assert_tables_identical(reference, indexed)


def test_reference_and_indexed_agree_under_pruning(truth, acoustics, pair_rng) -> None:
    intervals = make_intervals(
        [(100.0, 100.0, 1.5), (300.0, 300.0, 1.5)],
        [(0.0, 3600.0), (0.0, 3600.0)],
    )
    reference = match_reference(truth, intervals, acoustics, pair_rng, max_range_m=120.0)
    indexed = match_indexed(truth, intervals, acoustics, pair_rng, max_range_m=120.0)
    assert len(reference) > 0
    _assert_tables_identical(reference, indexed)


def test_pruning_preserves_the_surviving_rows_bit_for_bit(truth, acoustics, pair_rng) -> None:
    """A pruned run must be a strict row subset of the unpruned run."""
    intervals = make_intervals([(200.0, 200.0, 1.5)], [(0.0, 3600.0)])

    unpruned = match_indexed(truth, intervals, acoustics, pair_rng)
    pruned = match_indexed(truth, intervals, acoustics, pair_rng, max_range_m=150.0)

    assert 0 < len(pruned) < len(unpruned)
    keep = np.isin(unpruned.call_index, pruned.call_index)
    assert np.array_equal(unpruned.call_index[keep], pruned.call_index)
    assert np.array_equal(unpruned.p_detect[keep], pruned.p_detect)
    assert np.array_equal(unpruned.detected[keep], pruned.detected)


def test_matching_is_invariant_to_the_order_intervals_are_evaluated_in(
    truth, acoustics, pair_rng
) -> None:
    """Evaluation order must not matter -- but receiver *identity* must.

    The intervals are permuted while keeping each row's ``receiver_id``, so the
    same physical receivers are evaluated in a different sequence. Sorting the
    two tables back into a canonical key order must recover identical results.
    """
    positions = [(100.0, 100.0, 1.5), (200.0, 200.0, 1.5), (300.0, 300.0, 1.5)]
    windows = [(0.0, 1200.0), (600.0, 1800.0), (1200.0, 2400.0)]
    intervals = make_intervals(positions, windows)

    forward = match_indexed(truth, intervals, acoustics, pair_rng)
    permuted = match_indexed(
        truth, intervals.select(np.array([2, 0, 1])), acoustics, pair_rng
    )

    assert len(forward) == len(permuted)
    a = np.lexsort((forward.call_index, forward.receiver_id))
    b = np.lexsort((permuted.call_index, permuted.receiver_id))
    assert np.array_equal(forward.receiver_id[a], permuted.receiver_id[b])
    assert np.array_equal(forward.call_index[a], permuted.call_index[b])
    assert np.array_equal(forward.p_detect[a], permuted.p_detect[b])
    assert np.array_equal(forward.detected[a], permuted.detected[b])


def test_receiver_identity_changes_the_draws(truth, acoustics, pair_rng) -> None:
    """The complement of the test above: two receivers at the same place and
    time are independent observers, not duplicates of one another."""
    intervals = make_intervals(
        [(200.0, 200.0, 1.5), (200.0, 200.0, 1.5)], [(0.0, 3600.0), (0.0, 3600.0)]
    )
    table = match_indexed(truth, intervals, acoustics, pair_rng)
    first = table.receiver_id == 0
    second = table.receiver_id == 1
    assert np.array_equal(table.call_index[first], table.call_index[second])
    assert not np.array_equal(table.p_detect[first], table.p_detect[second])


# --------------------------------------------------------------------------
# Disturbance-thinned call sets keep stable pair identity
# --------------------------------------------------------------------------


def test_thinned_calls_keep_their_original_pair_draws(truth, acoustics, pair_rng) -> None:
    """A suppressed call must not shift its neighbours' draws."""
    intervals = make_intervals([(200.0, 200.0, 1.5)], [(0.0, 3600.0)])
    full = match_indexed(truth, intervals, acoustics, pair_rng)

    keep = np.ones(len(truth.calls), dtype=bool)
    keep[::3] = False
    thinned = match_indexed(
        truth,
        intervals,
        acoustics,
        pair_rng,
        calls=truth.calls.select(keep),
        call_uid=np.nonzero(keep)[0],
    )

    surviving = np.isin(full.call_index, thinned.call_index)
    assert np.array_equal(full.call_index[surviving], thinned.call_index)
    assert np.array_equal(full.p_detect[surviving], thinned.p_detect)
    assert np.array_equal(full.detected[surviving], thinned.detected)


def test_thinned_calls_require_explicit_uids(truth, acoustics, pair_rng) -> None:
    intervals = make_intervals([(200.0, 200.0, 1.5)], [(0.0, 3600.0)])
    keep = np.ones(len(truth.calls), dtype=bool)
    keep[0] = False
    with pytest.raises(ValueError, match="call_uid is required"):
        match_indexed(truth, intervals, acoustics, pair_rng, calls=truth.calls.select(keep))


# --------------------------------------------------------------------------
# Range bound
# --------------------------------------------------------------------------


def test_prune_disabled_by_default_returns_infinite_range() -> None:
    cfg = make_config()
    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    assert cfg.acoustics.detection_prune_p_epsilon == 0.0
    r = conservative_max_range_m(species, [SENSOR], cfg.acoustics, min_ambient_db=30.0)
    assert r == float("inf")


def test_range_bound_is_finite_and_monotone_in_its_inputs() -> None:
    cfg = make_config(
        acoustics={"detection_prune_p_epsilon": 1e-4, "air_absorption_db_per_m": 0.01}
    )
    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    base = conservative_max_range_m(species, [SENSOR], cfg.acoustics, min_ambient_db=30.0)
    assert np.isfinite(base) and base > 0.0

    # A stricter epsilon admits more marginal detections, so widens the bound.
    stricter = conservative_max_range_m(
        species,
        [SENSOR],
        cfg.acoustics.model_copy(update={"detection_prune_p_epsilon": 1e-8}),
        min_ambient_db=30.0,
    )
    assert stricter > base

    # More attenuation shortens it.
    lossier = conservative_max_range_m(
        species,
        [SENSOR],
        cfg.acoustics.model_copy(update={"air_absorption_db_per_m": 0.05}),
        min_ambient_db=30.0,
    )
    assert lossier < base

    # A noisier floor shortens it.
    noisier = conservative_max_range_m(
        species, [SENSOR], cfg.acoustics, min_ambient_db=60.0
    )
    assert noisier < base


def test_range_bound_honours_the_hard_override() -> None:
    cfg = make_config(acoustics={"max_detection_range_m": 250.0})
    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    assert conservative_max_range_m(
        species, [SENSOR], cfg.acoustics, min_ambient_db=30.0
    ) == 250.0


def test_required_snr_is_monotone_in_epsilon() -> None:
    cfg = make_config()
    assert required_snr_db(cfg.acoustics, 1e-8) < required_snr_db(cfg.acoustics, 1e-2)


def test_conservative_range_does_not_discard_detected_pairs(truth, acoustics) -> None:
    """Empirical soundness: nothing the unpruned model detected is pruned away."""
    cfg = make_config(acoustics={"detection_prune_p_epsilon": 1e-6})
    species = SpeciesConfig.from_yaml(cfg.community.species_config)
    r_max = conservative_max_range_m(species, [SENSOR], cfg.acoustics, min_ambient_db=25.0)

    rng = PairRandom(SeedManager(8080).replication(0), "platform/static/sensor")
    intervals = make_intervals([(200.0, 200.0, 1.5)], [(0.0, 3600.0)])

    unpruned = match_indexed(truth, intervals, cfg.acoustics, rng)
    pruned = match_indexed(truth, intervals, cfg.acoustics, rng, max_range_m=r_max)

    detected_unpruned = set(unpruned.call_index[unpruned.detected].tolist())
    detected_pruned = set(pruned.call_index[pruned.detected].tolist())
    assert detected_unpruned == detected_pruned

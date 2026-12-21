"""Tests for the counter-based per-pair random draws.

The properties that matter are structural rather than statistical: a pair's
draws must not depend on batch composition, ordering, or chunking, because that
is what lets the optimized matcher be compared to the reference matcher by
exact equality (Gate 2). Uniformity and independence are checked too, but
loosely -- this is a mixing function, not a cryptographic primitive.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.simulation.pair_rng import PairRandom
from forest_acoustics.simulation.seeds import SeedManager


@pytest.fixture()
def pair_rng() -> PairRandom:
    return PairRandom(SeedManager(20260803).replication(0), "platform/static/sensor")


# --------------------------------------------------------------------------
# Position independence: the properties Gate 2 rests on
# --------------------------------------------------------------------------


def test_draws_are_independent_of_batch_composition(pair_rng: PairRandom) -> None:
    receivers = np.array([3, 3, 7, 7, 11], dtype=np.int64)
    calls = np.array([0, 5, 0, 5, 9], dtype=np.int64)

    full_normal, full_uniform = pair_rng.draws(receivers, calls)

    # Evaluate one pair entirely on its own.
    solo_normal, solo_uniform = pair_rng.draws(receivers[2:3], calls[2:3])
    assert solo_normal[0] == full_normal[2]
    assert solo_uniform[0] == full_uniform[2]


def test_draws_are_independent_of_order(pair_rng: PairRandom) -> None:
    receivers = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    calls = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    order = np.array([4, 0, 3, 1, 2])

    forward_normal, forward_uniform = pair_rng.draws(receivers, calls)
    shuffled_normal, shuffled_uniform = pair_rng.draws(receivers[order], calls[order])

    assert np.array_equal(shuffled_normal, forward_normal[order])
    assert np.array_equal(shuffled_uniform, forward_uniform[order])


def test_draws_are_independent_of_chunking(pair_rng: PairRandom) -> None:
    receivers = np.repeat(np.arange(20, dtype=np.int64), 5)
    calls = np.tile(np.arange(5, dtype=np.int64), 20)

    whole_normal, whole_uniform = pair_rng.draws(receivers, calls)

    chunks = range(0, 100, 7)
    chunked_normal = np.concatenate(
        [pair_rng.propagation_normal(receivers[i : i + 7], calls[i : i + 7]) for i in chunks]
    )
    chunked_uniform = np.concatenate(
        [pair_rng.detection_uniform(receivers[i : i + 7], calls[i : i + 7]) for i in chunks]
    )

    assert np.array_equal(chunked_normal, whole_normal)
    assert np.array_equal(chunked_uniform, whole_uniform)


def test_pruning_a_pair_does_not_disturb_the_others(pair_rng: PairRandom) -> None:
    """Directly the property that makes the range prune result-preserving."""
    receivers = np.array([2, 4, 6, 8], dtype=np.int64)
    calls = np.array([1, 1, 1, 1], dtype=np.int64)
    keep = np.array([True, False, True, True])

    full_uniform = pair_rng.detection_uniform(receivers, calls)
    pruned_uniform = pair_rng.detection_uniform(receivers[keep], calls[keep])

    assert np.array_equal(pruned_uniform, full_uniform[keep])


def test_empty_input_returns_empty_output(pair_rng: PairRandom) -> None:
    normal, uniform = pair_rng.draws(
        np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    )
    assert normal.shape == (0,)
    assert uniform.shape == (0,)


# --------------------------------------------------------------------------
# Independence across the two axes
# --------------------------------------------------------------------------


def test_different_receivers_get_different_draws(pair_rng: PairRandom) -> None:
    calls = np.arange(64, dtype=np.int64)
    a = pair_rng.detection_uniform(np.zeros(64, dtype=np.int64), calls)
    b = pair_rng.detection_uniform(np.ones(64, dtype=np.int64), calls)
    assert not np.array_equal(a, b)
    assert abs(float(np.corrcoef(a, b)[0, 1])) < 0.3


def test_different_calls_get_different_draws(pair_rng: PairRandom) -> None:
    receivers = np.arange(64, dtype=np.int64)
    a = pair_rng.detection_uniform(receivers, np.zeros(64, dtype=np.int64))
    b = pair_rng.detection_uniform(receivers, np.ones(64, dtype=np.int64))
    assert not np.array_equal(a, b)
    assert abs(float(np.corrcoef(a, b)[0, 1])) < 0.3


def test_transposing_the_identifiers_changes_the_draw(pair_rng: PairRandom) -> None:
    """(r, c) and (c, r) must not collide."""
    a = pair_rng.detection_uniform(np.array([3]), np.array([9]))
    b = pair_rng.detection_uniform(np.array([9]), np.array([3]))
    assert a[0] != b[0]


def test_propagation_and_detection_lanes_are_independent(pair_rng: PairRandom) -> None:
    receivers = np.repeat(np.arange(50, dtype=np.int64), 20)
    calls = np.tile(np.arange(20, dtype=np.int64), 50)
    normal, uniform = pair_rng.draws(receivers, calls)
    assert abs(float(np.corrcoef(normal, uniform)[0, 1])) < 0.1


# --------------------------------------------------------------------------
# Distributional sanity
# --------------------------------------------------------------------------


def test_uniform_draws_are_in_range_and_roughly_uniform(pair_rng: PairRandom) -> None:
    receivers = np.repeat(np.arange(200, dtype=np.int64), 100)
    calls = np.tile(np.arange(100, dtype=np.int64), 200)
    u = pair_rng.detection_uniform(receivers, calls)

    assert u.shape == (20_000,)
    assert np.all(u >= 0.0) and np.all(u < 1.0)
    assert abs(float(u.mean()) - 0.5) < 0.01
    counts, _ = np.histogram(u, bins=10, range=(0.0, 1.0))
    assert np.all(counts > 1600) and np.all(counts < 2400)


def test_normal_draws_are_approximately_standard_normal(pair_rng: PairRandom) -> None:
    receivers = np.repeat(np.arange(200, dtype=np.int64), 100)
    calls = np.tile(np.arange(100, dtype=np.int64), 200)
    z = pair_rng.propagation_normal(receivers, calls)

    assert abs(float(z.mean())) < 0.03
    assert abs(float(z.std()) - 1.0) < 0.03
    assert np.all(np.isfinite(z))


# --------------------------------------------------------------------------
# Seeding
# --------------------------------------------------------------------------


def test_reproducible_across_fresh_managers() -> None:
    receivers = np.arange(32, dtype=np.int64)
    calls = np.arange(32, dtype=np.int64)
    a = PairRandom(SeedManager(7).replication(1), "platform/uav/sensor")
    b = PairRandom(SeedManager(7).replication(1), "platform/uav/sensor")
    assert np.array_equal(
        a.detection_uniform(receivers, calls), b.detection_uniform(receivers, calls)
    )


def test_namespace_replication_and_master_seed_all_change_the_draws() -> None:
    receivers = np.arange(32, dtype=np.int64)
    calls = np.arange(32, dtype=np.int64)

    def draw(seed: int, rep: int, namespace: str) -> np.ndarray:
        return PairRandom(SeedManager(seed).replication(rep), namespace).detection_uniform(
            receivers, calls
        )

    reference = draw(7, 1, "platform/uav/sensor")
    assert not np.array_equal(reference, draw(7, 1, "platform/ugv/sensor"))
    assert not np.array_equal(reference, draw(7, 2, "platform/uav/sensor"))
    assert not np.array_equal(reference, draw(8, 1, "platform/uav/sensor"))


def test_unknown_namespace_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown RNG namespace"):
        PairRandom(SeedManager(1).replication(0), "platform/uav/not_a_namespace")

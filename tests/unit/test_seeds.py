"""Unit tests for deterministic seed management (forest_acoustics.simulation.seeds)."""

import numpy as np
import pytest

from forest_acoustics.simulation.seeds import STREAM_NAMES, SeedManager


def test_reproducible_across_fresh_managers() -> None:
    a = SeedManager(42).generator("calls").random(5)
    b = SeedManager(42).generator("calls").random(5)
    assert np.array_equal(a, b)


def test_same_manager_same_stream_is_repeatable() -> None:
    manager = SeedManager(42)
    first = manager.generator("calls").random(5)
    second = manager.generator("calls").random(5)
    assert np.array_equal(first, second)


def test_streams_are_independent() -> None:
    manager = SeedManager(7)
    calls = manager.generator("calls").random(5)
    sensor = manager.generator("sensor").random(5)
    assert not np.array_equal(calls, sensor)


def test_all_stream_names_pairwise_independent() -> None:
    manager = SeedManager(123)
    draws = [manager.generator(name).random(5) for name in STREAM_NAMES]
    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            assert not np.array_equal(draws[i], draws[j])


def test_all_stream_names_return_usable_generators() -> None:
    manager = SeedManager(1)
    assert len(STREAM_NAMES) == 8
    for name in STREAM_NAMES:
        generator = manager.generator(name)
        assert isinstance(generator, np.random.Generator)
        values = generator.random(3)
        assert values.shape == (3,)
        assert np.all((values >= 0.0) & (values < 1.0))


def test_unknown_stream_raises_value_error() -> None:
    manager = SeedManager(42)
    with pytest.raises(ValueError):
        manager.generator("not_a_real_stream")


def test_replications_are_independent_of_each_other() -> None:
    manager = SeedManager(42)
    rep0 = manager.replication(0).generator("calls").random(5)
    rep1 = manager.replication(1).generator("calls").random(5)
    assert not np.array_equal(rep0, rep1)


def test_replications_are_independent_of_master_streams() -> None:
    manager = SeedManager(42)
    master_calls = manager.generator("calls").random(5)
    rep_calls = manager.replication(0).generator("calls").random(5)
    assert not np.array_equal(master_calls, rep_calls)


def test_replication_reproducible_across_fresh_managers() -> None:
    a = SeedManager(42).replication(3).generator("sensor").random(4)
    b = SeedManager(42).replication(3).generator("sensor").random(4)
    assert np.array_equal(a, b)


def test_replication_sets_replication_id() -> None:
    manager = SeedManager(42)
    assert manager.replication_id is None
    child = manager.replication(5)
    assert child.replication_id == 5
    assert child.master_seed == manager.master_seed


def test_replication_seed_differs_across_replications() -> None:
    manager = SeedManager(42)
    seeds = {manager.replication(rep_id).replication_seed() for rep_id in range(5)}
    assert len(seeds) == 5


def test_replication_seed_stable_across_runs() -> None:
    a = SeedManager(42).replication(3).replication_seed()
    b = SeedManager(42).replication(3).replication_seed()
    assert a == b
    assert isinstance(a, int)


def test_different_master_seeds_produce_different_streams() -> None:
    a = SeedManager(1).generator("landscape").random(5)
    b = SeedManager(2).generator("landscape").random(5)
    assert not np.array_equal(a, b)

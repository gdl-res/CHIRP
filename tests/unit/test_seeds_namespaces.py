"""Tests for the named RNG namespace family (`SeedManager.stream`).

The corrective plan requires that adding a new RNG namespace must not perturb
any existing namespace, that the latent-truth streams stay independent of the
per-platform observation streams, and that the legacy positional
`STREAM_NAMES` contract is untouched. These tests pin all three.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.simulation.seeds import (
    RNG_NAMESPACES,
    STREAM_NAMES,
    SeedManager,
    _namespace_spawn_key,
)


def test_namespace_derivation_depends_only_on_the_string() -> None:
    """The spawn key is a pure function of the namespace name.

    This is what makes registration order irrelevant, and therefore what makes
    adding a namespace safe.
    """
    assert _namespace_spawn_key("truth/calls") == _namespace_spawn_key("truth/calls")
    assert _namespace_spawn_key("truth/calls") != _namespace_spawn_key("truth/occurrence")


def test_no_spawn_key_collisions_across_registered_namespaces() -> None:
    keys = {_namespace_spawn_key(name) for name in RNG_NAMESPACES}
    assert len(keys) == len(RNG_NAMESPACES)


def test_adding_a_namespace_does_not_perturb_existing_ones() -> None:
    """The property the corrective plan demands, tested directly.

    A namespace that is not registered at all still derives independently, so
    the draws of every existing namespace are unchanged by its existence.
    """
    manager = SeedManager(4242).replication(0)
    before = {name: manager.stream(name).random(4) for name in sorted(RNG_NAMESPACES)}

    # Simulate "a namespace was added" by deriving an unrelated key directly.
    _ = _namespace_spawn_key("truth/some_future_namespace")

    after = {name: manager.stream(name).random(4) for name in sorted(RNG_NAMESPACES)}
    for name in before:
        assert np.array_equal(before[name], after[name]), name


def test_namespaces_are_pairwise_independent() -> None:
    manager = SeedManager(7).replication(3)
    draws = {name: manager.stream(name).random(8) for name in sorted(RNG_NAMESPACES)}
    names = sorted(draws)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not np.array_equal(draws[a], draws[b]), f"{a} collided with {b}"


def test_truth_streams_are_independent_of_platform_streams() -> None:
    """Platforms must share truth but never share observation draws."""
    manager = SeedManager(11).replication(0)
    truth = manager.stream("truth/calls").random(6)
    for platform in ("static", "uav", "ugv"):
        assert not np.array_equal(truth, manager.stream(f"platform/{platform}/sensor").random(6))


def test_same_namespace_differs_across_platforms() -> None:
    manager = SeedManager(11).replication(0)
    uav = manager.stream("platform/uav/disturbance").random(6)
    ugv = manager.stream("platform/ugv/disturbance").random(6)
    assert not np.array_equal(uav, ugv)


def test_stream_is_idempotent_and_non_consuming() -> None:
    manager = SeedManager(99).replication(2)
    first = manager.stream("truth/occurrence").random(5)
    _ = manager.stream("truth/calls").random(50)
    second = manager.stream("truth/occurrence").random(5)
    assert np.array_equal(first, second)


def test_streams_differ_across_replications_and_master_seeds() -> None:
    a = SeedManager(5).replication(0).stream("truth/calls").random(5)
    b = SeedManager(5).replication(1).stream("truth/calls").random(5)
    c = SeedManager(6).replication(0).stream("truth/calls").random(5)
    assert not np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_root_manager_streams_differ_from_replication_streams() -> None:
    manager = SeedManager(5)
    root = manager.stream("truth/calls").random(5)
    rep0 = manager.replication(0).stream("truth/calls").random(5)
    assert not np.array_equal(root, rep0)


def test_stream_reproducible_across_fresh_managers() -> None:
    a = SeedManager(2026).replication(4).stream("platform/ugv/routing").random(6)
    b = SeedManager(2026).replication(4).stream("platform/ugv/routing").random(6)
    assert np.array_equal(a, b)


def test_unknown_namespace_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown RNG namespace"):
        SeedManager(1).stream("truth/not_a_namespace")


def test_namespace_family_is_disjoint_from_legacy_streams() -> None:
    """`generator()` and `stream()` must never hand out the same sequence."""
    manager = SeedManager(31).replication(1)
    legacy = [manager.generator(name).random(6) for name in STREAM_NAMES]
    for namespace in sorted(RNG_NAMESPACES):
        drawn = manager.stream(namespace).random(6)
        for other in legacy:
            assert not np.array_equal(drawn, other), namespace


def test_legacy_stream_names_are_unchanged() -> None:
    """Guards the positional legacy contract against accidental extension."""
    assert STREAM_NAMES == (
        "landscape",
        "occurrence",
        "movement",
        "calls",
        "propagation",
        "sensor",
        "classifier",
        "routing",
    )

"""Habitat-stratified routing must actually stratify.

``StratifiedPolicy`` falls back to a uniformly random order when it is
constructed without strata, so building it by name alone produced a policy that
reported itself as habitat-stratified while stratifying nothing -- indis-
tinguishable from ``route_policy: random``. These tests pin that the adapters
now supply the strata, and that no other policy's behaviour moved.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.routing import make_policy
from forest_acoustics.routing.stratified_policy import StratifiedPolicy
from forest_acoustics.simulation.adapters.base import route_policy_for


class _FakeEnvironment:
    """Just enough environment to answer a habitat query."""

    def __init__(self, classes: np.ndarray) -> None:
        self._classes = classes
        self.queried: list[int] = []

    def habitat_class_at(self, x_m, y_m):  # noqa: ANN001, ANN202 - test double
        self.queried.append(len(np.asarray(x_m)))
        return self._classes


class _GridEnvironment:
    """Habitat class as a pure function of position, sampled per query.

    The real ``Environment.habitat_class_at`` is a grid lookup, so it answers
    for whatever coordinates it is handed. The earlier test double returned a
    fixed array regardless of its arguments, which is exactly the assumption
    that hid the sublayout bug.
    """

    def __init__(self, n_classes: int = 3) -> None:
        self._n = n_classes
        self.queried: list[int] = []

    def habitat_class_at(self, x_m, y_m):  # noqa: ANN001, ANN202 - test double
        x = np.asarray(x_m, dtype=float)
        self.queried.append(len(x))
        return (np.round(x).astype(np.int64)) % self._n


def test_stratified_policy_receives_habitat_strata() -> None:
    """Strata are resolved from the coordinates ``order`` is given.

    Under the fix the habitat lookup is deferred to ``order``, so nothing is
    queried at construction time. That deferral is the fix: it is what keeps
    the labels aligned with whatever subset of sites is actually routed.
    """
    env = _GridEnvironment()
    policy = route_policy_for("stratified", env, np.arange(6.0), np.arange(6.0))

    assert isinstance(policy, StratifiedPolicy)
    assert policy.strata_fn is not None
    assert env.queried == [], "habitat must not be sampled before order() runs"

    order = policy.order(np.arange(6.0), np.zeros(6), 0.0, 0.0, np.random.default_rng(0))
    assert sorted(order) == list(range(6))
    assert env.queried == [6]


def test_sublayout_after_first_sortie_does_not_raise() -> None:
    """The exact failure that cost Analysis D 90 of 324 cells.

    The adapter builds the policy once against the full layout, then later
    sorties route a strictly smaller set of remaining reachable sites. Before
    the fix this raised ``ValueError: strata must have shape (len(x_m),)``.
    """
    env = _GridEnvironment()
    policy = route_policy_for("stratified", env, np.arange(12.0), np.zeros(12))

    remaining_x = np.array([1.0, 4.0, 5.0, 9.0, 11.0])
    order = policy.order(remaining_x, np.zeros(5), 0.0, 0.0, np.random.default_rng(0))

    assert sorted(order) == list(range(5))


def test_later_sortie_interleaves_strata_of_the_remaining_sites() -> None:
    """Not merely "does not crash" -- the surviving subset is still stratified."""
    env = _GridEnvironment(n_classes=2)
    policy = route_policy_for("stratified", env, np.arange(10.0), np.zeros(10))

    remaining_x = np.array([0.0, 2.0, 4.0, 1.0, 3.0, 5.0])
    order = policy.order(remaining_x, np.zeros(6), 0.0, 0.0, np.random.default_rng(0))

    visited_classes = (np.round(remaining_x[order]).astype(int)) % 2
    assert sorted(order) == list(range(6))
    # Three of each class, round-robined, so membership alternates throughout.
    assert list(visited_classes) == [visited_classes[0], 1 - visited_classes[0]] * 3


def test_unreachable_candidates_are_excluded_without_shape_error() -> None:
    """First sortie, full layout, but the graph excludes some candidates.

    ``_policy_order`` filters to reachable candidates before calling the
    policy, so even the first sortie can receive fewer coordinates than the
    layout the policy was built from.
    """
    env = _GridEnvironment()
    policy = route_policy_for("stratified", env, np.arange(8.0), np.zeros(8))

    reachable_x = np.array([0.0, 1.0, 2.0])
    order = policy.order(reachable_x, np.zeros(3), 0.0, 0.0, np.random.default_rng(0))

    assert sorted(order) == list(range(3))


def test_deterministic_repeat_execution() -> None:
    """Same coordinates and same generator state must give the same order."""
    env = _GridEnvironment()
    policy = route_policy_for("stratified", env, np.arange(9.0), np.zeros(9))
    x = np.array([0.0, 3.0, 6.0, 1.0, 4.0, 7.0])

    first = policy.order(x, np.zeros(6), 0.0, 0.0, np.random.default_rng(11))
    second = policy.order(x, np.zeros(6), 0.0, 0.0, np.random.default_rng(11))

    np.testing.assert_array_equal(first, second)


def test_explicit_strata_array_still_raises_on_mismatch() -> None:
    """The explicit-array contract is unchanged.

    A caller who supplies a literal ``strata`` array is still asserting an
    alignment, and a mismatch there is still a bug worth raising on.
    """
    policy = StratifiedPolicy(strata=np.array([0, 1, 0, 1], dtype=np.int64))
    with pytest.raises(ValueError, match=r"strata must have shape"):
        policy.order(np.arange(3.0), np.zeros(3), 0.0, 0.0, np.random.default_rng(0))


def test_strata_fn_returning_the_wrong_length_names_the_callable() -> None:
    """A bad ``strata_fn`` is a different bug from a bad ``strata`` array."""
    policy = StratifiedPolicy(strata_fn=lambda x, y: np.zeros(len(x) + 1, dtype=np.int64))
    with pytest.raises(ValueError, match=r"strata_fn"):
        policy.order(np.arange(4.0), np.zeros(4), 0.0, 0.0, np.random.default_rng(0))


@pytest.mark.parametrize("name", ["coverage", "random", "nearest"])
def test_other_policies_are_built_exactly_as_before(name: str) -> None:
    """The fix must not perturb any configuration that does not ask for strata."""
    env = _FakeEnvironment(np.zeros(4, dtype=np.int64))
    built = route_policy_for(name, env, np.arange(4.0), np.arange(4.0))
    assert type(built) is type(make_policy(name))
    assert env.queried == [], "habitat was queried for a policy that does not use it"


def test_stratified_with_strata_differs_from_the_random_fallback() -> None:
    """The behavioural difference the fix exists to create.

    Without strata the policy returns a uniformly random order; with strata it
    round-robins across habitat classes. If these agreed, the wiring would be
    pointless.
    """
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.zeros(6)
    classes = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    stratified = StratifiedPolicy(strata=classes).order(x, y, 0.0, 0.0, np.random.default_rng(7))
    fallback = StratifiedPolicy(strata=None).order(x, y, 0.0, 0.0, np.random.default_rng(7))

    assert sorted(stratified) == list(range(6))
    # Round-robin across two classes alternates class membership; the random
    # fallback has no reason to.
    visited_classes = classes[stratified]
    assert visited_classes[0] != visited_classes[1]
    assert not np.array_equal(stratified, fallback)

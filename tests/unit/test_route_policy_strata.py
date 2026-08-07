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


def test_stratified_policy_receives_habitat_strata() -> None:
    classes = np.array([0, 1, 0, 1, 2, 2], dtype=np.int64)
    env = _FakeEnvironment(classes)
    policy = route_policy_for("stratified", env, np.arange(6.0), np.arange(6.0))

    assert isinstance(policy, StratifiedPolicy)
    assert policy.strata is not None
    np.testing.assert_array_equal(policy.strata, classes)
    assert env.queried == [6]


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

    stratified = StratifiedPolicy(strata=classes).order(
        x, y, 0.0, 0.0, np.random.default_rng(7)
    )
    fallback = StratifiedPolicy(strata=None).order(
        x, y, 0.0, 0.0, np.random.default_rng(7)
    )

    assert sorted(stratified) == list(range(6))
    # Round-robin across two classes alternates class membership; the random
    # fallback has no reason to.
    visited_classes = classes[stratified]
    assert visited_classes[0] != visited_classes[1]
    assert not np.array_equal(stratified, fallback)

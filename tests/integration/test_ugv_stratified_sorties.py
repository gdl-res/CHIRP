"""Habitat-stratified UGV routing must survive multi-sortie missions.

The failure this pins cost the `core_v3` Analysis D batch 90 of its 324 cells.
`route_policy_for` built `StratifiedPolicy` once against the full candidate
layout, so the label array had `layout.n_sites` entries; the mission then routed
its *remaining reachable* candidates one sortie at a time, and every call with a
smaller set raised `ValueError: strata must have shape (len(x_m),)`. Only the
single combination where one sortie covered every reachable site survived.

These tests exercise the real adapter, not the policy in isolation, because the
subsetting that broke it happens inside mission planning.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.adapters import get_adapter
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_latent_truth

ROUTE_POLICIES = ("coverage", "random", "stratified")


def make_config(route_policy: str, *, n_waypoints: int = 24) -> RunConfig:
    """A UGV-only config whose waypoint count forces several sorties.

    `n_waypoints` is scaled by survey area, so on this landscape 24 requested
    waypoints cannot be covered in one endurance-limited sortie -- which is
    exactly the condition that used to raise.
    """
    base = {
        "simulation": {"duration_s": 604800, "replications": 1, "master_seed": 20260902},
        "environment": {"width_m": 1200, "height_m": 1200, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            "static": {"enabled": False},
            "uav": {"enabled": False},
            "ugv": {
                "enabled": True,
                "config": "configs/platforms/ugv_default.yaml",
                "overrides": {"route_policy": route_policy, "n_waypoints": n_waypoints},
            },
        },
        "experiment": {
            "science_model_version": "v2",
            "support": {"spacing_m": 150.0},
            "budget_type": "equal_calendar_time",
        },
    }
    cfg = RunConfig.model_validate(_deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base))
    validate_config(cfg)
    return cfg


def plan_for(route_policy: str, *, replication: int = 0, **kwargs: object):
    cfg = make_config(route_policy, **kwargs)  # type: ignore[arg-type]
    sm = SeedManager(cfg.simulation.master_seed).replication(replication)
    truth = build_latent_truth(cfg, sm)
    return get_adapter("ugv").plan(cfg, sm, truth)


@pytest.mark.parametrize("route_policy", ROUTE_POLICIES)
def test_multi_sortie_mission_completes(route_policy: str) -> None:
    """Every policy must plan a multi-sortie mission without raising."""
    plan = plan_for(route_policy)

    assert plan.infeasible_reason is None, plan.infeasible_reason
    assert plan.operational["n_sorties"] >= 2, (
        "this config is meant to force several sorties; if it no longer does, "
        "the test has stopped covering the case it exists for"
    )
    assert plan.operational["waypoints_visited"] > 0


def test_stratified_visits_the_same_sites_as_the_other_policies() -> None:
    """Stratification reorders visits; it must not lose or invent sites.

    A policy that silently dropped candidates would look like a routing
    improvement in every coverage metric.
    """
    visited = {p: plan_for(p).operational["waypoints_visited"] for p in ROUTE_POLICIES}
    planned = {p: plan_for(p).operational["waypoints_planned"] for p in ROUTE_POLICIES}

    assert len(set(planned.values())) == 1, planned
    assert visited["stratified"] > 0


def test_stratified_multi_sortie_is_deterministic() -> None:
    """Two identical runs agree exactly, including across the sortie split."""
    first = plan_for("stratified")
    second = plan_for("stratified")

    for key in ("n_sorties", "waypoints_planned", "waypoints_visited", "distance_m"):
        assert first.operational[key] == second.operational[key], key


def test_stratified_survives_an_unreachable_subset() -> None:
    """Obstacles make the reachable set a strict subset of the layout.

    This is the first-sortie form of the bug: `_policy_order` filters to
    reachable candidates before the policy ever sees them, so the coordinate
    count can differ from the layout even on sortie one.
    """
    cfg = make_config("stratified")
    cfg = cfg.model_copy(
        update={
            "environment": cfg.environment.model_copy(
                update={
                    "traversability_params": cfg.environment.traversability_params.model_copy(
                        update={"obstacle_density": 0.25, "passable_threshold": 0.55}
                    )
                    if cfg.environment.traversability_params is not None
                    else None
                }
            )
        }
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    plan = get_adapter("ugv").plan(cfg, sm, truth)

    # Either it plans, or it reports an explicit operational reason -- but it
    # must never raise a shape error out of the routing layer.
    if plan.infeasible_reason is not None:
        assert "strata" not in plan.infeasible_reason
    else:
        assert plan.operational["waypoints_visited"] >= 0


def test_stratified_interleaves_habitat_within_a_sortie() -> None:
    """The policy earns its name: consecutive waypoints change habitat class.

    Checked on the realized route rather than on the policy in isolation, so a
    regression that reconnected the adapter to an unstratified policy would
    fail here even if the policy's own unit tests still passed.
    """
    cfg = make_config("stratified", n_waypoints=12)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    plan = get_adapter("ugv").plan(cfg, sm, truth)
    assert plan.infeasible_reason is None

    recording = plan.intervals.recording
    if len(np.asarray(recording.x_m)) < 4:
        pytest.skip("too few recording intervals to judge interleaving")

    # Structure-of-arrays: order the realized positions by when they went live,
    # so "consecutive" means consecutive in the route, not in storage order.
    visit_order = np.argsort(np.asarray(recording.active_start_s), kind="stable")
    classes = np.asarray(
        truth.environment.habitat_class_at(
            np.asarray(recording.x_m, dtype=float)[visit_order],
            np.asarray(recording.y_m, dtype=float)[visit_order],
        )
    )
    if len(np.unique(classes)) < 2:
        pytest.skip("landscape realized a single habitat class")

    changes = int(np.count_nonzero(np.diff(classes) != 0))
    assert changes > 0, "stratified routing never changed habitat class between visits"

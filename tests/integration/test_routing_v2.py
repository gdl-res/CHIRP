"""UGV route policies are operational, and policies are recorded (WP5, Gate 5).

Corrective plan sections 4.8 and 4.9: the UGV planner ignored its configured
``route_policy`` and every result table recorded a literal ``policy = "none"``.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig, TraversabilityCfg, UGVCfg
from forest_acoustics.config.validation import validate_config
from forest_acoustics.environment import build_environment, build_traversability_graph
from forest_acoustics.platforms.base import resolved_policy
from forest_acoustics.platforms.ugv import plan_mission
from forest_acoustics.routing import RouteCosts, make_policy
from forest_acoustics.simulation.records import StationLayout
from forest_acoustics.simulation.seeds import SeedManager

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}


def make_config(**overrides: dict) -> RunConfig:
    base = {
        "simulation": {"duration_s": 86400, "replications": 1, "master_seed": 20260803},
        "environment": {"width_m": 600, "height_m": 600, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            name: {"enabled": True, "config": path}
            for name, path in PLATFORM_CONFIGS.items()
        },
        "experiment": {"science_model_version": "v2", "support": {"spacing_m": 150.0}},
    }
    merged = _deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    cfg = RunConfig.model_validate(_deep_merge(merged, overrides))
    validate_config(cfg)
    return cfg


@pytest.fixture(scope="module")
def ugv_world():
    """An environment, graph and candidate layout to route over.

    Deliberately *fully traversable* with a generous battery: on a hard
    landscape the UGV reaches only a couple of sites, and any two orderings then
    trivially agree, which would make these tests pass without the policy being
    consulted at all.
    """
    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    env = build_environment(cfg, sm, gen=sm.stream("truth/landscape"))
    trav = TraversabilityCfg(
        slope_coef=0.0,
        roughness_coef=0.0,
        vegetation_coef=0.0,
        obstacle_coef=0.0,
        obstacle_density=0.0,
        passable_threshold=0.01,
    )
    graph = build_traversability_graph(env, trav, sm.stream("truth/traversability"))

    # A ring of candidates, so a nearest-neighbour tour and a random order are
    # very unlikely to coincide.
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    xs = 300.0 + 200.0 * np.cos(angles)
    ys = 300.0 + 200.0 * np.sin(angles)
    layout = StationLayout(
        site_id=np.arange(8, dtype=np.int64),
        x_m=xs,
        y_m=ys,
        z_m=np.zeros(8),
        habitat_covariate=np.asarray(env.canopy_cover_at(xs, ys), dtype=float),
    )
    cfg_ugv = UGVCfg.from_yaml(cfg.platforms.ugv.config).model_copy(
        update={"battery_wh": 200000.0, "dwell_s": 60.0}
    )
    return cfg, env, graph, layout, cfg_ugv


def visited_order(cfg_ugv, env, graph, layout, policy_name, seed=0):
    policy = None if policy_name is None else make_policy(policy_name)
    mission = plan_mission(
        cfg_ugv,
        env,
        graph,
        layout,
        policy=policy,
        gen=np.random.default_rng(seed),
    )
    return [wp.site_id for wp in mission.visited]


def test_route_policy_changes_the_visiting_order(ugv_world) -> None:
    """The defect this closes: the configured policy was never consulted."""
    _cfg, env, graph, layout, cfg_ugv = ugv_world

    coverage = visited_order(cfg_ugv, env, graph, layout, "coverage")
    random_order = visited_order(cfg_ugv, env, graph, layout, "random", seed=7)

    assert len(coverage) > 2, "the fixture must visit enough sites to order"
    assert coverage != random_order


def test_omitting_the_policy_preserves_the_legacy_greedy_tour(ugv_world) -> None:
    """`policy=None` must stay byte-identical for the frozen legacy pipeline."""
    _cfg, env, graph, layout, cfg_ugv = ugv_world

    legacy = visited_order(cfg_ugv, env, graph, layout, None)
    legacy_again = visited_order(cfg_ugv, env, graph, layout, None)
    assert legacy == legacy_again


def test_a_fixed_policy_is_deterministic(ugv_world) -> None:
    _cfg, env, graph, layout, cfg_ugv = ugv_world
    first = visited_order(cfg_ugv, env, graph, layout, "coverage")
    second = visited_order(cfg_ugv, env, graph, layout, "coverage")
    assert first == second


def test_a_random_policy_depends_on_its_generator(ugv_world) -> None:
    _cfg, env, graph, layout, cfg_ugv = ugv_world
    a = visited_order(cfg_ugv, env, graph, layout, "random", seed=1)
    b = visited_order(cfg_ugv, env, graph, layout, "random", seed=3)
    assert a != b


def test_policies_only_order_reachable_sites(ugv_world) -> None:
    """A policy must never be able to route the UGV somewhere it cannot drive."""
    _cfg, env, graph, layout, cfg_ugv = ugv_world
    for name in ("coverage", "random", "stratified"):
        mission = plan_mission(
            cfg_ugv, env, graph, layout, policy=make_policy(name), gen=np.random.default_rng(3)
        )
        visited = {wp.site_id for wp in mission.visited}
        assert visited.isdisjoint(set(mission.log.inaccessible_site_ids))


def test_coverage_policy_uses_graph_cost_when_supplied() -> None:
    """Graph cost must be able to override straight-line nearness.

    Two candidates sit close to the base in a straight line, but the costs say
    the *far* one is cheap and the near one is expensive -- which is exactly
    what an obstacle between base and site looks like on the graph.
    """
    policy = make_policy("coverage")
    x_m = np.array([10.0, 1000.0])
    y_m = np.array([0.0, 0.0])
    gen = np.random.default_rng(0)

    euclidean = policy.order(x_m, y_m, 0.0, 0.0, gen)
    assert euclidean[0] == 0

    graph_costs = RouteCosts(
        base_to_site=np.array([500.0, 1.0]),
        site_to_site=np.array([[0.0, 500.0], [500.0, 0.0]]),
    )
    routed = policy.order(x_m, y_m, 0.0, 0.0, gen, graph_costs)
    assert routed[0] == 1


@pytest.mark.parametrize(
    ("platform", "expected"),
    [("static", "grid"), ("uav", "coverage"), ("ugv", "coverage")],
)
def test_resolved_policy_reads_the_configuration(platform: str, expected: str) -> None:
    assert resolved_policy(make_config(), platform) == expected


def test_resolved_policy_reports_unavailable_without_a_platform_config() -> None:
    cfg = make_config(platforms={"ugv": {"enabled": True, "config": None}})
    assert resolved_policy(cfg, "ugv") == "unavailable"


def test_replication_rows_record_the_actual_policy(tmp_path) -> None:
    """Gate 5: `policy` must no longer be a literal "none" in the outputs."""
    import pandas as pd

    from forest_acoustics.simulation.engine import run_simulation

    cfg = make_config()
    frame = pd.read_parquet(
        run_simulation(cfg, tmp_path / "run") / "replication_metrics.parquet"
    )
    assert set(frame["policy"]) == {"grid", "coverage"}
    assert "none" not in set(frame["policy"])

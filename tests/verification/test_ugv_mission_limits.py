"""Verification tests: UGV-mission limiting-case invariants (CLAUDE.md's
Milestone-4 acceptance criteria; math-model doc SS12-13).

Targets CLAUDE.md's Milestone-4 acceptance bullets verbatim:

- "paths respect obstacles";
- "disconnected targets are reported";
- "payload and sensor ablations are possible";

plus the general Priority-0 requirements "UGV cannot cross impassable
terrain", "identical seeds produce identical outputs", and the UGV design
section's payload -> speed / payload -> energy / payload -> sensor-quality
tradeoffs (math-model doc SS12.4, eq. 96-99).

This is a verification-layer re-establishment of those invariants against
the real shipped Milestone-4 scenario/platform configs
(``configs/experiments/m4_ugv.yaml`` / ``configs/platforms/ugv_default.yaml``),
matching the pattern ``tests/verification/test_uav_mission_limits.py`` uses
for Milestone 3 (independent of ``tests/unit/test_platforms_ugv.py``, which
checks the same underlying functions in isolation with ad hoc synthetic
environments/parameters -- some overlap with that file is expected and
intentional, per the established verification-layer pattern). The
sensor-gain -> detection-rate mechanism (via ``observe_calls``) and the
full-pipeline determinism check (via ``run_ugv_survey``) are not covered by
the unit-test layer at all.

Import order note: mirrors ``tests/verification/test_traversability_limits.py``
/ ``test_uav_mission_limits.py`` (``config``, ``environment``, ``acoustics``,
``platforms``, ``simulation.seeds``, ``simulation.ugv_survey``, with
``forest_acoustics.inference`` never imported here) to avoid the
``forest_acoustics.inference`` <-> ``forest_acoustics.simulation.engine``
circular-import fragility documented in
``tests/verification/test_occupancy_recovery.py``'s module docstring (a
pre-existing, already-reported source issue, not fixed here per this task's
tests-only scope).
"""

from __future__ import annotations

import numpy as np

from forest_acoustics.acoustics import observe_calls
from forest_acoustics.config import RunConfig, TraversabilityCfg, UGVCfg, load_config
from forest_acoustics.environment import (
    Environment,
    TraversabilityGraph,
    build_environment,
    build_traversability_graph,
)
from forest_acoustics.platforms import (
    plan_ugv_mission,
    ugv_drive_power_w,
    ugv_effective_speed_ms,
    ugv_sensor_quality_db,
)
from forest_acoustics.simulation.records import CallSet, StationLayout
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.ugv_survey import run_ugv_survey

M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"
UGV_CONFIG_PATH = "configs/platforms/ugv_default.yaml"
SPECIES_IDS = ["test_species"]


def _m4_config() -> RunConfig:
    return load_config(M4_CONFIG_PATH)


def _env() -> Environment:
    cfg = _m4_config()
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


def _trav_cfg() -> TraversabilityCfg:
    cfg = _m4_config()
    tcfg = cfg.environment.traversability_params
    assert tcfg is not None
    return tcfg


def _graph(env: Environment, tcfg: TraversabilityCfg, seed: int = 7) -> TraversabilityGraph:
    return build_traversability_graph(env, tcfg, np.random.default_rng(seed))


def _ugv_cfg(**overrides: object) -> UGVCfg:
    cfg = UGVCfg.from_yaml(UGV_CONFIG_PATH)
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    return cfg


def _grid_layout(env: Environment, ncols: int, nrows: int) -> StationLayout:
    """A regular ``ncols x nrows`` lattice of candidate sites spanning `env`'s
    extent (an interior lattice, matching the placement convention
    :mod:`forest_acoustics.simulation.ugv_survey`'s own
    ``_candidate_waypoint_grid`` uses, reimplemented locally since that
    helper is private to its own module).
    """
    width_m = env.grid.width_m
    height_m = env.grid.height_m
    xs = (np.arange(ncols) + 0.5) / ncols * width_m
    ys = (np.arange(nrows) + 0.5) / nrows * height_m
    xx, yy = np.meshgrid(xs, ys)
    x_m = xx.ravel()
    y_m = yy.ravel()
    n = x_m.shape[0]
    return StationLayout(
        site_id=np.arange(n, dtype=np.int64),
        x_m=x_m,
        y_m=y_m,
        z_m=np.zeros(n, dtype=np.float64),
        habitat_covariate=np.zeros(n, dtype=np.float64),
    )


def _make_calls(n: int, x_m: float, level_db: float, center_frequency_hz: float) -> CallSet:
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        t_s=np.zeros(n),
        x_m=np.full(n, x_m),
        y_m=np.zeros(n),
        z_m=np.full(n, 1.5),
        level_db=np.full(n, level_db),
        center_frequency_hz=np.full(n, center_frequency_hz),
        bandwidth_hz=np.full(n, 500.0),
        duration_s=np.full(n, 0.3),
        species_ids=SPECIES_IDS,
    )


# ---------------------------------------------------------------------------
# "Paths respect obstacles."
# ---------------------------------------------------------------------------


def test_mission_paths_never_traverse_an_impassable_cell() -> None:
    """Every waypoint the planned mission actually visits sits on a passable
    graph node, and every leg it drives (base -> first waypoint -> ... ->
    last waypoint -> base) is a graph shortest path made up exclusively of
    passable-cell nodes -- CLAUDE.md's "paths respect obstacles" and "UGV
    cannot cross impassable terrain", re-checked against the real shipped
    m4 scenario/platform configuration (rather than a hand-built synthetic
    map, as the unit-test layer uses).
    """
    env = _env()
    tcfg = _trav_cfg()
    graph = _graph(env, tcfg)
    cfg = _ugv_cfg()
    layout = _grid_layout(env, ncols=4, nrows=4)

    mission = plan_ugv_mission(cfg, env, graph, layout)
    assert mission.log.waypoints_visited > 0

    base_x_m = cfg.base_x_m if cfg.base_x_m is not None else env.grid.width_m / 2.0
    base_y_m = cfg.base_y_m if cfg.base_y_m is not None else env.grid.height_m / 2.0
    base_node = graph.world_to_node(base_x_m, base_y_m)
    assert base_node is not None

    node_sequence = [base_node]
    for wp in mission.visited:
        node = graph.world_to_node(wp.x_m, wp.y_m)
        assert node is not None
        iy, ix = int(graph.node_iy[node]), int(graph.node_ix[node])
        assert bool(graph.passable[iy, ix])
        node_sequence.append(node)
    node_sequence.append(base_node)

    for src, dst in zip(node_sequence[:-1], node_sequence[1:], strict=True):
        path = graph.shortest_path(src, dst)
        assert len(path) > 0
        for node in path:
            iy, ix = int(graph.node_iy[node]), int(graph.node_ix[node])
            assert bool(graph.passable[iy, ix])


# ---------------------------------------------------------------------------
# "Disconnected targets are reported."
# ---------------------------------------------------------------------------


def test_mission_reports_inaccessible_sites_on_a_fragmented_map() -> None:
    """A high-`obstacle_density` variant of the shipped m4 traversability
    config genuinely fragments the map (as
    ``tests/verification/test_traversability_limits.py`` establishes
    computationally): the planned mission must then report a nonzero count
    of inaccessible candidate sites, those sites' ids must never appear
    among the visited waypoints, and the mission must still complete its
    return-to-base leg without violating the energy reserve -- an
    inaccessible target is a reported outcome, never a crash or a silently
    skipped return leg.
    """
    env = _env()
    tcfg = _trav_cfg().model_copy(update={"obstacle_density": 0.5})
    graph = _graph(env, tcfg, seed=99)
    cfg = _ugv_cfg()
    layout = _grid_layout(env, ncols=4, nrows=4)

    mission = plan_ugv_mission(cfg, env, graph, layout)

    assert mission.log.waypoints_inaccessible > 0
    visited_site_ids = {wp.site_id for wp in mission.visited}
    inaccessible_ids = set(mission.log.inaccessible_site_ids)
    assert visited_site_ids.isdisjoint(inaccessible_ids)
    assert mission.log.waypoints_inaccessible == len(inaccessible_ids)

    assert mission.log.returned_to_base is True
    assert mission.log.reserve_violated is False


# ---------------------------------------------------------------------------
# "UGV returns before reserve violation" / small battery visits fewer sites.
# ---------------------------------------------------------------------------


def test_small_battery_returns_before_reserve_violation_large_battery_visits_all() -> None:
    env = _env()
    tcfg = _trav_cfg()
    graph = _graph(env, tcfg)
    layout = _grid_layout(env, ncols=3, nrows=3)

    small = _ugv_cfg(battery_wh=15.0)
    large = _ugv_cfg(battery_wh=200_000.0)

    mission_small = plan_ugv_mission(small, env, graph, layout)
    mission_large = plan_ugv_mission(large, env, graph, layout)

    for mission, cfg in ((mission_small, small), (mission_large, large)):
        assert mission.log.returned_to_base is True
        assert mission.log.reserve_violated is False
        eps_wh = 1e-6 * cfg.battery_wh
        assert mission.log.energy_wh <= cfg.battery_wh * (1.0 - cfg.reserve_fraction) + eps_wh

    assert mission_small.log.waypoints_visited < mission_large.log.waypoints_visited
    assert mission_large.log.waypoints_visited == layout.n_sites


# ---------------------------------------------------------------------------
# "Payload and sensor ablations are possible": payload -> speed / energy.
# ---------------------------------------------------------------------------


def test_higher_payload_strictly_reduces_speed_and_raises_drive_power() -> None:
    light = _ugv_cfg(payload_mass_kg=0.5)
    heavy = _ugv_cfg(payload_mass_kg=40.0)

    assert ugv_effective_speed_ms(heavy) < ugv_effective_speed_ms(light)
    assert ugv_effective_speed_ms(heavy) > 0.0

    fixed_speed_ms = 1.0
    assert ugv_drive_power_w(heavy, fixed_speed_ms) > ugv_drive_power_w(light, fixed_speed_ms)


def test_higher_payload_gives_nonincreasing_waypoints_visited_on_same_route() -> None:
    """The same energy-constrained candidate set, planned once at low
    payload and once at high payload with a shared battery too small for
    the heavier payload's higher drive power, must never let the heavier
    payload visit *more* waypoints than the lighter one -- the mechanism by
    which payload trades off against mission coverage (eq. 98/99).
    """
    env = _env()
    tcfg = _trav_cfg()
    graph = _graph(env, tcfg)
    layout = _grid_layout(env, ncols=3, nrows=3)

    light = _ugv_cfg(payload_mass_kg=0.5, battery_wh=80.0)
    heavy = _ugv_cfg(payload_mass_kg=60.0, battery_wh=80.0)
    assert ugv_effective_speed_ms(heavy) < ugv_effective_speed_ms(light)

    mission_light = plan_ugv_mission(light, env, graph, layout)
    mission_heavy = plan_ugv_mission(heavy, env, graph, layout)

    assert mission_heavy.log.waypoints_visited <= mission_light.log.waypoints_visited
    assert mission_heavy.log.waypoints_visited < mission_light.log.waypoints_visited


# ---------------------------------------------------------------------------
# "Payload and sensor ablations are possible": payload -> sensor quality,
# and the mechanism by which a sensor-quality bonus improves detection.
# ---------------------------------------------------------------------------


def test_sensor_quality_zero_gain_is_equal_sensor_ablation_positive_gain_is_not() -> None:
    equal_sensor = _ugv_cfg(sensor_quality_gain_per_kg=0.0, payload_mass_kg=40.0)
    payload_realistic = _ugv_cfg(sensor_quality_gain_per_kg=0.5, payload_mass_kg=40.0)

    assert ugv_sensor_quality_db(equal_sensor) == 0.0
    assert ugv_sensor_quality_db(payload_realistic) > 0.0


def test_higher_sensor_gain_db_yields_at_least_as_many_detections() -> None:
    """The mechanism by which a heavier/better payload's sensor-quality
    bonus (``ugv_sensor_quality_db``, fed into ``observe_calls`` as
    ``sensor_gain_db``) actually improves detection: holding every call and
    every random draw fixed, only raising ``sensor_gain_db`` must not
    decrease -- and, for a realistic near-threshold SNR regime, strictly
    increases -- detection probability and the empirical detection rate.
    """
    env = _env()
    cfg = _m4_config()
    ugv_cfg = UGVCfg.from_yaml(UGV_CONFIG_PATH)
    calls = _make_calls(n=300, x_m=10.0, level_db=70.0, center_frequency_hz=2000.0)

    low_gain = observe_calls(
        calls,
        0.0,
        0.0,
        2.0,
        ugv_cfg.sensor,
        env,
        cfg.acoustics,
        np.random.default_rng(1),
        platform_noise_db=18.0,
        sensor_gain_db=0.0,
    )
    high_gain = observe_calls(
        calls,
        0.0,
        0.0,
        2.0,
        ugv_cfg.sensor,
        env,
        cfg.acoustics,
        np.random.default_rng(1),
        platform_noise_db=18.0,
        sensor_gain_db=6.0,
    )

    assert np.all(high_gain.p_detect >= low_gain.p_detect - 1e-9)
    assert high_gain.p_detect.mean() > low_gain.p_detect.mean()
    assert high_gain.detected.mean() >= low_gain.detected.mean()


# ---------------------------------------------------------------------------
# "Identical seeds produce identical outputs."
# ---------------------------------------------------------------------------


def test_run_ugv_survey_identical_seed_gives_identical_mission_and_detections() -> None:
    cfg = _m4_config()

    result_a = run_ugv_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_ugv_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert result_a.mission == result_b.mission
    assert result_a.n_detections == result_b.n_detections
    assert result_a.n_calls == result_b.n_calls
    assert np.array_equal(result_a.z_true, result_b.z_true)
    assert np.array_equal(result_a.layout.x_m, result_b.layout.x_m)
    assert np.array_equal(result_a.layout.site_id, result_b.layout.site_id)
    assert result_a.operational == result_b.operational

"""Tests for the per-platform receiver-interval emitters.

The invariants here are what let the matcher treat three very different
sampling designs uniformly, and what give WP4 a single place to enforce the
survey-window boundary.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.models import UAVCfg, UGVCfg
from forest_acoustics.environment import build_environment
from forest_acoustics.platforms.budget import prepare_platform_cfg
from forest_acoustics.platforms.static import StaticNetwork
from forest_acoustics.platforms.uav import plan_mission as plan_uav_mission
from forest_acoustics.simulation import uav_survey as legacy_uav
from forest_acoustics.simulation.receivers import (
    concat_intervals,
    empty_intervals,
    static_intervals,
    uav_intervals,
)
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_ecological_support

from .test_matching import SENSOR, make_config, make_intervals


def build_support(cfg):
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    env = build_environment(cfg, sm, gen=sm.stream("truth/landscape"))
    return build_ecological_support(cfg, env), env, sm


def static_network(cfg, env, sm):
    from forest_acoustics.config.models import StaticStationCfg

    static_cfg = StaticStationCfg.from_yaml(cfg.platforms.static.config)
    static_cfg = prepare_platform_cfg("static", static_cfg, cfg)
    return static_cfg, StaticNetwork.build(static_cfg, env, sm, cfg.simulation.duration_s)


# --------------------------------------------------------------------------
# Record invariants
# --------------------------------------------------------------------------


def test_intervals_reject_a_negative_duration_window() -> None:
    with pytest.raises(ValueError, match="active_end_s >= active_start_s"):
        make_intervals([(0.0, 0.0, 1.0)], [(100.0, 50.0)])


def test_intervals_reject_an_out_of_range_sensor_index() -> None:
    from forest_acoustics.simulation.records import ReceiverIntervals

    with pytest.raises(ValueError, match="sensor_index out of range"):
        ReceiverIntervals(
            receiver_id=np.zeros(1, dtype=np.int64),
            interval_id=np.zeros(1, dtype=np.int64),
            platform="static",
            receiver_target_site_id=np.zeros(1, dtype=np.int64),
            x_m=np.zeros(1),
            y_m=np.zeros(1),
            z_m=np.zeros(1),
            active_start_s=np.zeros(1),
            active_end_s=np.ones(1),
            occasion_index=np.zeros(1, dtype=np.int64),
            sensor_index=np.array([5], dtype=np.int64),
            sensors=[SENSOR],
            platform_mode=np.array(["static"], dtype=object),
            platform_noise_db=np.full(1, float("-inf")),
            sensor_gain_db=np.zeros(1),
            is_recording=np.ones(1, dtype=bool),
        )


def test_total_recording_time_counts_only_recording_intervals() -> None:
    intervals = make_intervals(
        [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)],
        [(0.0, 100.0), (100.0, 400.0)],
        recording=[True, False],
    )
    assert intervals.total_recording_time_s() == 100.0


def test_empty_intervals_are_valid_and_empty() -> None:
    intervals = empty_intervals("static", [SENSOR])
    assert len(intervals) == 0
    assert intervals.total_recording_time_s() == 0.0
    assert len(intervals.recording) == 0


def test_concat_renumbers_interval_ids_contiguously() -> None:
    a = make_intervals([(0.0, 0.0, 1.0)], [(0.0, 10.0)])
    b = make_intervals([(5.0, 5.0, 1.0)], [(10.0, 20.0)])
    joined = concat_intervals(a, b)
    assert len(joined) == 2
    assert np.array_equal(joined.interval_id, np.array([0, 1]))


def test_concat_rejects_mixed_platforms() -> None:
    a = make_intervals([(0.0, 0.0, 1.0)], [(0.0, 10.0)], platform="static")
    b = make_intervals([(0.0, 0.0, 1.0)], [(0.0, 10.0)], platform="uav")
    with pytest.raises(ValueError, match="different platforms"):
        concat_intervals(a, b)


# --------------------------------------------------------------------------
# Static
# --------------------------------------------------------------------------


def test_static_emits_one_interval_per_station_and_occasion() -> None:
    cfg = make_config()
    support, env, sm = build_support(cfg)
    _static_cfg, network = static_network(cfg, env, sm)

    intervals = static_intervals(network, support, duration_s=cfg.simulation.duration_s)

    assert len(intervals) == network.layout.n_sites * network.schedule.n_occasions
    assert np.all(intervals.platform_noise_db == float("-inf"))
    assert np.all(intervals.is_recording)
    assert len(np.unique(intervals.receiver_id)) == network.layout.n_sites


def test_static_duty_cycle_shortens_the_searchable_window() -> None:
    """The documented v2 behavior change: a duty-cycled station cannot hear
    the fraction of the occasion it is not recording."""
    # A long window, so the schedule fits inside it and the survey-window clip
    # (tested separately below) does not distort the duty-cycle ratio.
    cfg = make_config(simulation={"duration_s": 604800})
    support, env, sm = build_support(cfg)
    static_cfg, _network = static_network(cfg, env, sm)

    # `recording: "continuous"` forces duty_cycle to 1.0 in `build_schedule`,
    # so the duty cycle is only meaningful under a scheduled regime.
    full = StaticNetwork.build(
        static_cfg.model_copy(update={"recording": "scheduled", "duty_cycle": 1.0}),
        env,
        sm,
        cfg.simulation.duration_s,
    )
    half = StaticNetwork.build(
        static_cfg.model_copy(update={"recording": "scheduled", "duty_cycle": 0.5}),
        env,
        sm,
        cfg.simulation.duration_s,
    )

    full_intervals = static_intervals(full, support, duration_s=cfg.simulation.duration_s)
    half_intervals = static_intervals(half, support, duration_s=cfg.simulation.duration_s)

    assert len(half_intervals) == len(full_intervals)
    assert half_intervals.total_recording_time_s() == pytest.approx(
        0.5 * full_intervals.total_recording_time_s()
    )


def test_static_intervals_never_exceed_the_survey_window() -> None:
    """Gate 4 precondition, enforced centrally by the interval type."""
    cfg = make_config()
    support, env, sm = build_support(cfg)
    _static_cfg, network = static_network(cfg, env, sm)

    intervals = static_intervals(network, support, duration_s=cfg.simulation.duration_s)
    assert np.all(intervals.active_end_s <= cfg.simulation.duration_s)


def test_static_attrition_removes_intervals_after_the_loss_time() -> None:
    cfg = make_config()
    support, env, sm = build_support(cfg)
    _static_cfg, network = static_network(cfg, env, sm)

    alive = static_intervals(network, support, duration_s=cfg.simulation.duration_s)

    active_until = np.full(network.layout.n_sites, float("inf"))
    active_until[0] = 0.0  # station 0 lost immediately
    lost = static_intervals(
        network,
        support,
        duration_s=cfg.simulation.duration_s,
        station_active_until_s=active_until,
    )

    assert len(lost) < len(alive)
    assert 0 not in lost.receiver_id.tolist()


def test_static_receivers_are_attributed_to_support_cells() -> None:
    cfg = make_config()
    support, env, sm = build_support(cfg)
    _static_cfg, network = static_network(cfg, env, sm)

    intervals = static_intervals(network, support, duration_s=cfg.simulation.duration_s)
    assert np.all(intervals.receiver_target_site_id >= 0)
    assert np.all(intervals.receiver_target_site_id < support.n_sites)


# --------------------------------------------------------------------------
# UAV
# --------------------------------------------------------------------------


def uav_setup():
    cfg = make_config(
        platforms={
            "static": {"enabled": False},
            "uav": {"enabled": True, "config": "configs/platforms/uav_default.yaml"},
            "ugv": {"enabled": False},
        },
        simulation={"duration_s": 86400},
        environment={"width_m": 800, "height_m": 800},
    )
    support, env, sm = build_support(cfg)
    cfg_uav = UAVCfg.from_yaml(cfg.platforms.uav.config)
    layout = legacy_uav._build_candidate_layout(cfg_uav, env)
    bx, by = legacy_uav._resolve_base_xy(cfg_uav, env)
    route = legacy_uav._build_route(cfg_uav, layout, bx, by, sm.generator("routing"))
    mission = plan_uav_mission(cfg_uav, env, route)
    return cfg, cfg_uav, support, mission


def test_uav_arrival_times_match_the_legacy_replay() -> None:
    """The new recorded field must reproduce what the replay hack computed."""
    cfg, cfg_uav, _support, mission = uav_setup()
    _support2, env, sm = build_support(cfg)
    bx, by = legacy_uav._resolve_base_xy(cfg_uav, env)
    legacy = legacy_uav._reconstruct_arrival_times_s(cfg_uav, mission.visited, bx, by, 0.0)
    assert np.allclose(mission.arrival_times_s, legacy)


def test_uav_emits_one_interval_per_visited_waypoint_and_pass() -> None:
    cfg, cfg_uav, support, mission = uav_setup()
    passes = [[mission], [mission]]
    intervals = uav_intervals(
        cfg_uav,
        passes,
        [0.0, 40000.0],
        support,
        duration_s=cfg.simulation.duration_s,
        masking=True,
    )
    assert len(intervals) == 2 * len(mission.visited)
    assert set(intervals.occasion_index.tolist()) == {0, 1}
    assert np.all(intervals.is_recording)


def test_uav_dwell_sets_the_window_length() -> None:
    cfg, cfg_uav, support, mission = uav_setup()
    intervals = uav_intervals(
        cfg_uav, [[mission]], [0.0], support, duration_s=cfg.simulation.duration_s, masking=True
    )
    durations = intervals.active_end_s - intervals.active_start_s
    assert np.allclose(durations, cfg_uav.dwell_s)


def test_uav_masking_toggle_silences_platform_noise() -> None:
    cfg, cfg_uav, support, mission = uav_setup()
    loud = uav_intervals(
        cfg_uav, [[mission]], [0.0], support, duration_s=cfg.simulation.duration_s, masking=True
    )
    silent = uav_intervals(
        cfg_uav, [[mission]], [0.0], support, duration_s=cfg.simulation.duration_s, masking=False
    )
    assert np.all(np.isfinite(loud.platform_noise_db))
    assert np.all(silent.platform_noise_db == float("-inf"))


def test_uav_intervals_beyond_the_survey_window_are_dropped() -> None:
    cfg, cfg_uav, support, mission = uav_setup()
    intervals = uav_intervals(
        cfg_uav,
        [[mission]],
        [1.0e9],  # pass starts long after the survey ends
        support,
        duration_s=cfg.simulation.duration_s,
        masking=True,
    )
    assert len(intervals) == 0


def test_uav_intervals_are_time_ordered_within_a_pass() -> None:
    cfg, cfg_uav, support, mission = uav_setup()
    intervals = uav_intervals(
        cfg_uav, [[mission]], [0.0], support, duration_s=cfg.simulation.duration_s, masking=True
    )
    assert np.all(np.diff(intervals.active_start_s) >= 0)


# --------------------------------------------------------------------------
# UGV
# --------------------------------------------------------------------------


def test_ugv_settling_is_emitted_as_presence_only() -> None:
    """The WP3 hook: present and disturbing, but not yet listening."""
    from forest_acoustics.environment.traversability import build_traversability_graph
    from forest_acoustics.platforms.ugv import plan_mission as plan_ugv_mission
    from forest_acoustics.simulation import ugv_survey as legacy_ugv
    from forest_acoustics.simulation.receivers import ugv_intervals

    cfg = make_config(
        platforms={
            "static": {"enabled": False},
            "uav": {"enabled": False},
            "ugv": {"enabled": True, "config": "configs/platforms/ugv_default.yaml"},
        },
        simulation={"duration_s": 86400},
        environment={"width_m": 600, "height_m": 600},
    )
    support, env, sm = build_support(cfg)
    cfg_ugv = UGVCfg.from_yaml(cfg.platforms.ugv.config)
    from forest_acoustics.config.models import TraversabilityCfg

    trav_cfg = cfg.environment.traversability_params or TraversabilityCfg()
    graph = build_traversability_graph(env, trav_cfg, sm.stream("truth/traversability"))
    layout = legacy_ugv._build_candidate_layout(cfg_ugv, env)
    mission = plan_ugv_mission(cfg_ugv, env, graph, layout)

    if not mission.visited:
        pytest.skip("UGV reached no sites in this landscape")

    intervals = ugv_intervals(
        cfg_ugv, [[mission]], [0.0], support, duration_s=cfg.simulation.duration_s, masking=True
    )

    settling = intervals.select(intervals.platform_mode == "settling")
    recording = intervals.recording

    assert len(settling) > 0
    assert not np.any(settling.is_recording)
    assert np.all(recording.is_recording)
    # Settling precedes recording at the same receiver.
    assert settling.active_end_s[0] <= recording.active_start_s[0]
    # The matcher only ever sees the recording subset.
    assert len(recording) < len(intervals)

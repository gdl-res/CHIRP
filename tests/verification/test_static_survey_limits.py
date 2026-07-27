"""Verification tests: static-station-network limiting-case invariants.

Targets CLAUDE.md's "static stations do not move", "continuous recording
gives at least as much temporal coverage as a strict subset schedule",
"equal platform parameters produce equal expected performance" (here:
identical seed => identical output), and the Milestone-2 acceptance-criteria
expectation that a denser station network recovers more of the truly-present
species pool.

Import order note: `forest_acoustics.simulation.seeds`/`.survey` are
imported before `forest_acoustics.inference`, matching the safe order
established in `tests/verification/test_occupancy_recovery.py`'s docstring
(importing `forest_acoustics.inference` as the *first* `forest_acoustics`
import anywhere in a process triggers a genuine circular-import bug between
`forest_acoustics.inference` and `forest_acoustics.simulation.engine` --
see that file and the task report for the reproduction).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from forest_acoustics.config import RunConfig, StaticStationCfg, load_config
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.inference.richness import richness_recall
from forest_acoustics.platforms import StaticNetwork, build_schedule, place_stations
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey import run_static_survey

M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"


def _env_and_static_cfg() -> tuple[RunConfig, Environment, StaticStationCfg]:
    cfg = load_config(M2_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    env = build_environment(cfg, sm)
    assert cfg.platforms.static.config is not None
    static_cfg = StaticStationCfg.from_yaml(cfg.platforms.static.config)
    return cfg, env, static_cfg


# ---------------------------------------------------------------------------
# Stations do not move.
# ---------------------------------------------------------------------------


def test_place_stations_positions_are_fixed_given_seed() -> None:
    """Rebuilding a layout from an identically-seeded generator reproduces
    identical coordinates: a station's position is a pure function of
    (config, environment, seed), never of simulated time.
    """
    _, env, static_cfg = _env_and_static_cfg()
    layout_a = place_stations(static_cfg, env, np.random.default_rng(7))
    layout_b = place_stations(static_cfg, env, np.random.default_rng(7))
    assert np.array_equal(layout_a.x_m, layout_b.x_m)
    assert np.array_equal(layout_a.y_m, layout_b.y_m)
    assert np.array_equal(layout_a.z_m, layout_b.z_m)


def test_station_layout_has_one_coordinate_per_site_not_per_occasion() -> None:
    """`StationLayout` carries exactly one coordinate triple per site -- there
    is no occasion/time axis in the data model at all, so station positions
    are structurally time-invariant rather than merely "usually" unchanged.
    """
    _, env, static_cfg = _env_and_static_cfg()
    layout = place_stations(static_cfg, env, np.random.default_rng(0))
    assert layout.x_m.shape == (static_cfg.n_stations,)
    assert layout.y_m.shape == (static_cfg.n_stations,)
    assert layout.z_m.shape == (static_cfg.n_stations,)


def test_station_positions_are_invariant_to_number_of_recording_occasions() -> None:
    """`StaticNetwork.build` places one `StationLayout` (consuming only the
    "routing" RNG stream) and then reuses it, unmodified, across every
    recording occasion in the schedule -- placement never depends on
    `occasions`. If stations "moved" between occasions, changing the
    occasion count (same seed, same environment) would perturb the
    resulting coordinates; it does not.
    """
    cfg, env, static_cfg = _env_and_static_cfg()

    net_few = StaticNetwork.build(
        static_cfg.model_copy(update={"occasions": 1}),
        env,
        SeedManager(cfg.simulation.master_seed),
        survey_duration_s=cfg.simulation.duration_s,
    )
    net_many = StaticNetwork.build(
        static_cfg.model_copy(update={"occasions": 24}),
        env,
        SeedManager(cfg.simulation.master_seed),
        survey_duration_s=cfg.simulation.duration_s,
    )

    assert net_few.schedule.n_occasions == 1
    assert net_many.schedule.n_occasions == 24
    assert np.array_equal(net_few.layout.x_m, net_many.layout.x_m)
    assert np.array_equal(net_few.layout.y_m, net_many.layout.y_m)
    assert np.array_equal(net_few.layout.z_m, net_many.layout.z_m)


# ---------------------------------------------------------------------------
# Continuous recording >= a strict-subset (duty-cycled or fewer-occasion)
# schedule, in total recording time.
# ---------------------------------------------------------------------------


def test_continuous_recording_covers_at_least_as_much_time_as_duty_cycled() -> None:
    _, _, static_cfg = _env_and_static_cfg()
    continuous = static_cfg.model_copy(
        update={"recording": "continuous", "occasions": 6, "occasion_length_s": 3600.0}
    )
    subset = static_cfg.model_copy(
        update={
            "recording": "scheduled",
            "duty_cycle": 0.25,
            "occasions": 6,
            "occasion_length_s": 3600.0,
        }
    )

    schedule_continuous = build_schedule(continuous, survey_duration_s=86400.0)
    schedule_subset = build_schedule(subset, survey_duration_s=86400.0)

    assert schedule_continuous.total_recording_time_s() >= schedule_subset.total_recording_time_s()
    assert schedule_continuous.total_recording_time_s() > schedule_subset.total_recording_time_s()


def test_continuous_recording_covers_at_least_as_much_time_as_fewer_occasions() -> None:
    _, _, static_cfg = _env_and_static_cfg()
    full = static_cfg.model_copy(update={"recording": "continuous", "occasions": 6})
    fewer = static_cfg.model_copy(update={"recording": "continuous", "occasions": 2})

    schedule_full = build_schedule(full, survey_duration_s=86400.0)
    schedule_fewer = build_schedule(fewer, survey_duration_s=86400.0)

    assert schedule_full.total_recording_time_s() >= schedule_fewer.total_recording_time_s()
    assert schedule_full.total_recording_time_s() > schedule_fewer.total_recording_time_s()


# ---------------------------------------------------------------------------
# More stations -> higher mean richness recall, approaching the true
# richness ceiling of 1.0 at higher network density.
# ---------------------------------------------------------------------------


def _survey_cfg_with_n_stations(
    base_cfg: RunConfig, base_static_cfg: StaticStationCfg, n_stations: int, tmp_path: Path
) -> RunConfig:
    """Materialize a temp static-station YAML with `n_stations` substituted
    in, and return a `RunConfig` copy pointing `platforms.static.config` at
    it.

    `run_static_survey` loads `StaticStationCfg.from_yaml(cfg.platforms.static.config)`
    internally (see `forest_acoustics.simulation.survey`), so the cleanest
    way to vary `n_stations` through the public `run_static_survey` entry
    point -- without reaching into survey/platform internals -- is to write a
    modified config file to `tmp_path` and repoint the `RunConfig` at it via
    `model_copy`.

    A single, short occasion (rather than the `m2_static.yaml` default of 6
    hour-long occasions) is used deliberately: with the full-length default
    schedule, richness recall saturates at 1.0 even for a small network,
    which would make an increasing-density trend invisible. Shortening the
    schedule keeps detection effort modest enough that the trend across
    network sizes is actually observable.
    """
    static_cfg = base_static_cfg.model_copy(
        update={
            "n_stations": n_stations,
            "placement": "grid",
            "occasions": 1,
            "occasion_length_s": 120.0,
        }
    )
    static_path = tmp_path / f"static_n{n_stations}.yaml"
    with open(static_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(static_cfg.model_dump(mode="json"), f)

    return base_cfg.model_copy(
        update={
            "platforms": base_cfg.platforms.model_copy(
                update={
                    "static": base_cfg.platforms.static.model_copy(
                        update={"config": str(static_path)}
                    )
                }
            )
        }
    )


def test_more_stations_gives_higher_mean_richness_recall(tmp_path: Path) -> None:
    cfg = load_config(M2_CONFIG_PATH)
    assert cfg.platforms.static.config is not None
    static_cfg = StaticStationCfg.from_yaml(cfg.platforms.static.config)

    n_seeds = 20
    mean_recall_by_n: dict[int, float] = {}
    for n_stations in (4, 16, 49):
        survey_cfg = _survey_cfg_with_n_stations(cfg, static_cfg, n_stations, tmp_path)
        recalls = []
        for seed_offset in range(n_seeds):
            sm = SeedManager(cfg.simulation.master_seed + seed_offset * 1000).replication(0)
            result = run_static_survey(survey_cfg, sm)
            recalls.append(richness_recall(result.detection_history.y, result.z_true))
        mean_recall_by_n[n_stations] = float(np.mean(recalls))

    # Loose, directional check averaged over many independent replications
    # (not an exact-value regression): a denser network detects a larger
    # share of the truly-present species pool on average. Every replication
    # of `run_static_survey` is itself individually deterministic given its
    # seed (see `test_equal_seed_gives_identical_detection_history_and_metrics`
    # below), so this trend is fully reproducible, not merely "usually true".
    assert mean_recall_by_n[16] >= mean_recall_by_n[4] - 0.05
    assert mean_recall_by_n[49] >= mean_recall_by_n[16] - 0.05
    assert mean_recall_by_n[49] > mean_recall_by_n[4]


# ---------------------------------------------------------------------------
# Equal-parameter reproducibility.
# ---------------------------------------------------------------------------


def test_equal_seed_gives_identical_detection_history_and_metrics() -> None:
    cfg = load_config(M2_CONFIG_PATH)

    result_a = run_static_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_static_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert np.array_equal(result_a.detection_history.y, result_b.detection_history.y)
    assert np.array_equal(result_a.z_true, result_b.z_true)
    assert np.array_equal(result_a.psi_true, result_b.psi_true)
    assert np.array_equal(result_a.layout.x_m, result_b.layout.x_m)
    assert result_a.n_calls == result_b.n_calls
    assert result_a.n_detections == result_b.n_detections
    assert result_a.operational == pytest.approx(result_b.operational)

"""Tests for the edge-case features probing where mobile platforms are useful:

1. ``equal_labor`` budget (access/field-labour-limited static deployment),
2. static attrition (loss/theft/failure of deployed recorders),
3. the landscape-scale ``occupancy_map_rmse`` metric (breadth-rewarding),
4. source-localization error (a mic array beats single mics),
5. premium-sensor-only "cryptic" guilds (payload-driven detection),
6. animal movement (drift + nearest-site attribution).

All default to off / no-op, so prior behaviour is preserved (covered by the
existing survey determinism tests).
"""

from __future__ import annotations

import numpy as np
import yaml

from forest_acoustics.config import (
    BudgetType,
    StaticStationCfg,
    TraversabilityCfg,
    UAVCfg,
    load_config,
)
from forest_acoustics.ecology.movement import drift_calls, nearest_site_ids
from forest_acoustics.metrics.ecological import occupancy_map_rmse
from forest_acoustics.metrics.localization import (
    localization_capability_proxy_sum_count,
)
from forest_acoustics.platforms.budget import matched_labor_count, prepare_platform_cfg
from forest_acoustics.simulation.records import CallSet
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey import run_static_survey

_STATIC = "configs/experiments/m2_static.yaml"


def _env(cfg, width, obstacle, threshold):
    return cfg.model_copy(
        update={
            "environment": cfg.environment.model_copy(
                update={
                    "width_m": width,
                    "height_m": width,
                    "traversability_params": TraversabilityCfg(
                        intercept=2.4, passable_threshold=threshold, obstacle_density=obstacle
                    ),
                }
            )
        }
    )


# --- #1 equal_labor budget -------------------------------------------------


def test_matched_labor_count_falls_with_area_and_terrain() -> None:
    cfg = load_config(_STATIC)
    easy = matched_labor_count(_env(cfg, 400.0, 0.05, 0.40))
    hard = matched_labor_count(_env(cfg, 2000.0, 0.12, 0.55))
    assert easy > hard >= 1


def test_equal_labor_scales_static_but_not_mobile() -> None:
    cfg = _env(load_config(_STATIC), 2000.0, 0.12, 0.55)
    cfg = cfg.model_copy(
        update={
            "experiment": cfg.experiment.model_copy(
                update={"budget_type": BudgetType.equal_labor}
            )
        }
    )
    scfg = StaticStationCfg.from_yaml("configs/platforms/static_default.yaml")
    prepared = prepare_platform_cfg("static", scfg, cfg)
    assert prepared.n_stations == matched_labor_count(cfg)

    # A mobile platform is not per-site labour limited: equal_labor leaves its
    # waypoint pool alone (here with area scaling disabled, exactly unchanged).
    ucfg = UAVCfg.from_yaml("configs/platforms/uav_default.yaml")
    prepared_uav = prepare_platform_cfg("uav", ucfg, cfg)
    assert prepared_uav.n_waypoints == ucfg.n_waypoints


# --- #2 static attrition ---------------------------------------------------


def test_static_attrition_loses_stations_and_reduces_detections() -> None:
    cfg = load_config(_STATIC)
    baseline = run_static_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    assert baseline.operational["stations_lost"] == 0.0

    scfg = StaticStationCfg.from_yaml(cfg.platforms.static.config).model_copy(
        update={"attrition_rate_per_day": 5.0}  # aggressive: near-certain loss within a day
    )
    tmp = _write_static(cfg, scfg)
    attr = run_static_survey(tmp, SeedManager(cfg.simulation.master_seed).replication(0))
    assert attr.operational["stations_lost"] > 0.0
    assert attr.n_detections <= baseline.n_detections


def _write_static(cfg, scfg: StaticStationCfg):
    import tempfile
    from pathlib import Path

    p = Path(tempfile.mkdtemp()) / "static_attr.yaml"
    p.write_text(yaml.safe_dump(scfg.model_dump(mode="json")))
    return cfg.model_copy(
        update={
            "platforms": cfg.platforms.model_copy(
                update={"static": cfg.platforms.static.model_copy(update={"config": str(p)})}
            )
        }
    )


# --- #3 occupancy_map_rmse -------------------------------------------------


def test_occupancy_map_rmse_zero_when_fit_matches_truth() -> None:
    x = np.linspace(0.0, 1.0, 51)
    intercept = np.array([0.5, -1.0])
    coef = np.array([1.0, -0.5])
    r = occupancy_map_rmse(intercept, coef, intercept, coef, x)
    assert r == 0.0


def test_occupancy_map_rmse_penalises_wrong_slope() -> None:
    x = np.linspace(0.0, 1.0, 51)
    true_i = np.array([0.0])
    true_c = np.array([3.0])
    good = occupancy_map_rmse(true_i, true_c * 0.9, true_i, true_c, x)  # slope close
    bad = occupancy_map_rmse(true_i, true_c * 0.0, true_i, true_c, x)  # slope missed entirely
    assert bad > good > 0.0


def test_occupancy_map_rmse_empty_covariate_is_nan() -> None:
    r = occupancy_map_rmse(
        np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([1.0]), np.array([])
    )
    assert np.isnan(r)


# --- #6 animal movement (drift + nearest-site attribution) -----------------


def _tiny_callset(n: int) -> CallSet:
    return CallSet(
        species_index=np.zeros(n, dtype=np.int64),
        source_id=np.zeros(n, dtype=np.int64),
        t_s=np.linspace(0.0, 86400.0, n),
        x_m=np.full(n, 500.0),
        y_m=np.full(n, 500.0),
        z_m=np.zeros(n),
        level_db=np.full(n, 90.0),
        center_frequency_hz=np.full(n, 3000.0),
        bandwidth_hz=np.full(n, 1000.0),
        duration_s=np.full(n, 0.3),
        species_ids=["sp"],
    )


def test_drift_calls_is_identity_at_zero_speed() -> None:
    calls = _tiny_callset(5)
    out = drift_calls(calls, 1, 0.0, np.random.default_rng(0), 1000.0, 1000.0)
    assert out is calls


def test_drift_calls_moves_later_calls_farther() -> None:
    calls = _tiny_callset(5)  # t_s increases from 0 to 86400
    out = drift_calls(calls, 1, 500.0, np.random.default_rng(0), 2000.0, 2000.0)
    disp = np.hypot(out.x_m - 500.0, out.y_m - 500.0)
    assert disp[0] == 0.0  # t=0 call does not move
    assert np.all(np.diff(disp) >= -1e-9)  # monotone with emission time (pre-clip)
    assert disp[-1] > 0.0


def test_nearest_site_ids_picks_nearest() -> None:
    sx = np.array([0.0, 100.0])
    sy = np.array([0.0, 0.0])
    sid = np.array([10, 20], dtype=np.int64)
    got = nearest_site_ids(np.array([5.0, 90.0]), np.array([0.0, 0.0]), sx, sy, sid)
    assert got.tolist() == [10, 20]


def test_movement_changes_static_survey_outcome_and_is_deterministic() -> None:
    from forest_acoustics.simulation import run_static_survey

    cfg = load_config("configs/experiments/m2_static.yaml")

    def _move(speed):
        return cfg.model_copy(
            update={
                "community": cfg.community.model_copy(
                    update={"movement_speed_m_per_day": speed}
                )
            }
        )

    seed = cfg.simulation.master_seed
    still = run_static_survey(_move(0.0), SeedManager(seed).replication(0))
    moving_a = run_static_survey(_move(800.0), SeedManager(seed).replication(0))
    moving_b = run_static_survey(_move(800.0), SeedManager(seed).replication(0))
    # movement changes the detection outcome, and is reproducible for a fixed seed
    assert not np.array_equal(still.detection_history.y, moving_a.detection_history.y)
    assert np.array_equal(moving_a.detection_history.y, moving_b.detection_history.y)


# --- #4 localization error (array beats mono) ------------------------------


def test_localization_error_single_mic_is_source_to_sensor_distance() -> None:
    # one detected call 3-4-5 away from the sensor; mono => error == 5 m.
    cx = np.array([3.0, 100.0])
    cy = np.array([4.0, 100.0])
    detected = np.array([True, False])
    s, c = localization_capability_proxy_sum_count(cx, cy, detected, 0.0, 0.0, array_size=1)
    assert c == 1
    assert abs(s - 5.0) < 1e-9


def test_localization_error_array_reduces_by_element_count() -> None:
    cx = np.array([3.0])
    cy = np.array([4.0])
    detected = np.array([True])
    mono, _ = localization_capability_proxy_sum_count(cx, cy, detected, 0.0, 0.0, array_size=1)
    arr, _ = localization_capability_proxy_sum_count(cx, cy, detected, 0.0, 0.0, array_size=4)
    assert abs(arr - mono / 4.0) < 1e-9


def test_localization_error_no_detection_is_zero_count() -> None:
    s, c = localization_capability_proxy_sum_count(
        np.array([1.0]), np.array([1.0]), np.array([False]), 0.0, 0.0, array_size=2
    )
    assert (s, c) == (0.0, 0)


def test_ugv_array_localises_better_than_mono_static() -> None:
    from forest_acoustics.simulation import run_static_survey, run_ugv_survey

    s = load_config("configs/experiments/m2_static.yaml")
    g = load_config("configs/experiments/m4_ugv.yaml")
    g_arr = g.model_copy(
        update={
            "platforms": g.platforms.model_copy(
                update={
                    "ugv": g.platforms.ugv.model_copy(
                        update={"config": "configs/platforms/ugv_array.yaml"}
                    )
                }
            )
        }
    )
    static = run_static_survey(s, SeedManager(1).replication(0))
    ugv_arr = run_ugv_survey(g_arr, SeedManager(1).replication(0))
    assert (
        ugv_arr.operational["localization_error_m"]
        < static.operational["localization_error_m"]
    )


# --- #5 premium-sensor-only (cryptic) guilds -------------------------------


def test_cryptic_guilds_need_premium_sensor() -> None:
    """On the cryptic community, the cheap mono static recorder misses guilds it
    cannot hear (observed richness < true), and a UGV's premium array payload
    detects more of them than the same UGV under the equal (reference) sensor
    regime -- i.e. the advantage is payload-driven, not mobility."""
    from forest_acoustics.inference.richness import observed_richness, true_richness
    from forest_acoustics.simulation import run_static_survey, run_ugv_survey

    sbase = load_config("configs/experiments/m2_static.yaml")
    gbase = load_config("configs/experiments/m4_ugv.yaml")
    gbase = gbase.model_copy(
        update={
            "platforms": gbase.platforms.model_copy(
                update={
                    "ugv": gbase.platforms.ugv.model_copy(
                        update={"config": "configs/platforms/ugv_array.yaml"}
                    )
                }
            )
        }
    )

    def _crypt(cfg, regime):
        return cfg.model_copy(
            update={
                "community": cfg.community.model_copy(
                    update={"species_config": "configs/species/cryptic.yaml"}
                ),
                "experiment": cfg.experiment.model_copy(update={"sensor_regime": regime}),
            }
        )

    seed = sbase.simulation.master_seed
    static = run_static_survey(_crypt(sbase, "payload"), SeedManager(seed).replication(0))
    # Cheap mono static cannot hear every present guild -> richness ceiling < 1.
    sdh = static.detection_history
    assert observed_richness(sdh.y) < true_richness(sdh.z_true)

    ugv_array = run_ugv_survey(_crypt(gbase, "payload"), SeedManager(seed).replication(0))
    ugv_equal = run_ugv_survey(_crypt(gbase, "equal"), SeedManager(seed).replication(0))
    assert observed_richness(ugv_array.detection_history.y) > observed_richness(
        ugv_equal.detection_history.y
    )

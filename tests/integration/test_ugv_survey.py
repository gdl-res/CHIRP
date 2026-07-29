"""Integration tests for the Milestone-4 UGV-survey pipeline.

Exercises `forest_acoustics.simulation.ugv_survey.run_ugv_survey` directly
(one replication) and via the full `run_simulation` engine dispatch (using
`configs/experiments/m4_ugv.yaml`), plus regression checks that the
Milestone-1 stub path (`configs/experiments/smoke.yaml`), the Milestone-2
static-survey path (`configs/experiments/m2_static.yaml`), and the
Milestone-3 UAV-survey path (`configs/experiments/m3_uav.yaml`) still work
unchanged now that a fourth dispatch branch exists.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import yaml

from forest_acoustics.config import RunConfig, TraversabilityCfg, UGVCfg, load_config
from forest_acoustics.io import PROVENANCE_COLUMNS, read_parquet
from forest_acoustics.simulation.engine import run_simulation
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.ugv_survey import build_ugv_observation_rows, run_ugv_survey

M4_CONFIG_PATH = "configs/experiments/m4_ugv.yaml"
M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"
SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"


def _cleanup_results(output_dir: str) -> None:
    path = Path(output_dir)
    if path.exists():
        shutil.rmtree(path)


def _write_ugv_cfg(cfg: UGVCfg, tmp_path: Path, tag: str) -> Path:
    path = tmp_path / f"ugv_{tag}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.model_dump(mode="json"), f)
    return path


def _with_ugv_config_path(cfg: RunConfig, config_path: Path) -> RunConfig:
    return cfg.model_copy(
        update={
            "platforms": cfg.platforms.model_copy(
                update={
                    "ugv": cfg.platforms.ugv.model_copy(update={"config": str(config_path)}),
                }
            )
        }
    )


# ---------------------------------------------------------------------------
# run_ugv_survey: one replication
# ---------------------------------------------------------------------------


def test_run_ugv_survey_shapes_and_ranges() -> None:
    cfg = load_config(M4_CONFIG_PATH)
    assert cfg.platforms.ugv.config is not None
    ugv_cfg = UGVCfg.from_yaml(cfg.platforms.ugv.config)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)

    result = run_ugv_survey(cfg, sm)

    dh = result.detection_history
    n_species = len(result.species_ids)
    n_visited = result.layout.n_sites

    assert dh.y.shape == (n_species, n_visited, dh.n_occasions)
    assert dh.n_occasions == int(result.operational["n_passes"])
    assert result.z_true.shape == (n_species, n_visited)
    assert result.psi_true.shape == (n_species, n_visited)
    assert set(np.unique(dh.y)).issubset({0, 1})
    assert dh.z_true.dtype == np.bool_
    assert np.all((result.psi_true >= 0.0) & (result.psi_true <= 1.0))

    assert result.mission.returned_to_base is True
    assert result.mission.reserve_violated is False
    assert result.mission.waypoints_planned == ugv_cfg.n_waypoints
    assert (
        result.mission.waypoints_visited + result.mission.waypoints_inaccessible
        <= ugv_cfg.n_waypoints
    )

    assert result.n_detections <= result.n_calls
    assert result.n_calls >= 0
    assert result.n_detections >= 0


def test_run_ugv_survey_deterministic() -> None:
    cfg = load_config(M4_CONFIG_PATH)

    result_a = run_ugv_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_ugv_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert np.array_equal(result_a.detection_history.y, result_b.detection_history.y)
    assert result_a.n_detections == result_b.n_detections
    assert result_a.n_calls == result_b.n_calls
    assert np.array_equal(result_a.z_true, result_b.z_true)
    assert result_a.mission == result_b.mission


def test_run_ugv_survey_disturbance_reduces_or_maintains_detections() -> None:
    """Higher suppression amplitude can only thin calls, never add them, so
    (holding every other stream identical) full-amplitude suppression must
    yield no more detections than zero-amplitude suppression. This is a loose
    (``<=``, not strict) comparison: both configurations must at least run
    without error, and the ordering direction is the scientifically required
    invariant (CLAUDE.md "zero disturbance amplitude leaves calling
    unchanged" / disturbance can only suppress, not increase, calls here).
    """
    cfg = load_config(M4_CONFIG_PATH)
    zero_cfg = cfg.model_copy(
        update={"disturbance": cfg.disturbance.model_copy(update={"suppression_amplitude": 0.0})}
    )
    high_cfg = cfg.model_copy(
        update={"disturbance": cfg.disturbance.model_copy(update={"suppression_amplitude": 1.0})}
    )

    result_zero = run_ugv_survey(zero_cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_high = run_ugv_survey(high_cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert result_high.n_detections <= result_zero.n_detections
    assert result_zero.n_calls == result_high.n_calls


def test_build_ugv_observation_rows_shape_and_fields() -> None:
    cfg = load_config(M4_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_ugv_survey(cfg, sm)

    rows = build_ugv_observation_rows(result)

    dh = result.detection_history
    expected_n_rows = dh.n_species * dh.n_sites * dh.n_occasions
    assert len(rows) == expected_n_rows
    # The UGV now runs repeated tours (sorties) across the calendar window (see
    # forest_acoustics.simulation.sortie): one occasion per sortie (K >= 1),
    # not the single-tour K == 1.
    assert dh.n_occasions >= 1

    required_keys = {
        "species_id",
        "site_id",
        "occasion_index",
        "occasion_time_s",
        "detected",
        "z_true",
        "habitat_covariate",
    }
    for row in rows:
        assert required_keys.issubset(row.keys())
        assert row["detected"] in (0, 1)
        assert row["z_true"] in (0, 1)


# ---------------------------------------------------------------------------
# run_ugv_survey: inaccessible-site reporting
# ---------------------------------------------------------------------------


def test_run_ugv_survey_inaccessible_sites_reported(tmp_path: Path) -> None:
    """Force a high obstacle density so at least some candidate waypoints are
    plausibly unreachable, and check that whatever the count turns out to be,
    `waypoints_inaccessible` matches `len(inaccessible_site_ids)` and none of
    those ids appear among the visited sites' `site_id`s. This does not
    assume the specific obstacle realization disconnects any particular
    site -- only that the mission's own accounting is internally consistent
    and the pipeline still completes (returns to base) regardless.
    """
    cfg = load_config(M4_CONFIG_PATH)
    high_obstacle_trav = TraversabilityCfg(obstacle_density=0.6)
    cfg_obstacle = cfg.model_copy(
        update={
            "environment": cfg.environment.model_copy(
                update={"traversability_params": high_obstacle_trav}
            )
        }
    )

    result = run_ugv_survey(cfg_obstacle, SeedManager(cfg.simulation.master_seed).replication(0))

    assert result.mission.waypoints_inaccessible >= 0
    assert result.mission.waypoints_inaccessible == len(result.mission.inaccessible_site_ids)
    visited_site_ids = set(int(s) for s in result.layout.site_id)
    assert visited_site_ids.isdisjoint(set(result.mission.inaccessible_site_ids))
    assert result.mission.returned_to_base is True
    assert result.mission.reserve_violated is False


def test_run_ugv_survey_unplaceable_base_is_graceful_zero_site() -> None:
    """When the UGV base lands on impassable terrain with no passable graph node
    in range (``obstacle_density=1.0`` => every cell an obstacle), the survey
    must NOT raise: it returns a valid zero-site "could not deploy" result
    (0 visited sites, 0 detections, all candidates inaccessible), so an
    experiment cell in low-traversability terrain is recorded rather than
    crashing (see forest_acoustics.platforms.ugv.UGVBaseUnplaceableError)."""
    cfg = load_config(M4_CONFIG_PATH)
    impassable = cfg.model_copy(
        update={
            "environment": cfg.environment.model_copy(
                update={"traversability_params": TraversabilityCfg(obstacle_density=1.0)}
            )
        }
    )
    result = run_ugv_survey(impassable, SeedManager(cfg.simulation.master_seed).replication(0))

    assert result.operational["n_sites"] == 0.0
    assert result.n_detections == 0
    assert result.layout.n_sites == 0
    assert result.mission.waypoints_visited == 0
    assert result.mission.waypoints_inaccessible == cfg_n_waypoints(cfg)


def cfg_n_waypoints(cfg: RunConfig) -> int:
    assert cfg.platforms.ugv.config is not None
    return UGVCfg.from_yaml(cfg.platforms.ugv.config).n_waypoints


# ---------------------------------------------------------------------------
# run_ugv_survey: payload -> sensor-quality ablation
# ---------------------------------------------------------------------------


def test_run_ugv_survey_sensor_quality_ablation(tmp_path: Path) -> None:
    """`sensor_quality_gain_per_kg=0.0` is the documented equal-sensor
    ablation (CLAUDE.md "Provide equal-sensor scenarios so that payload
    advantage is not confounded with platform mobility"): the mission's
    realized sensor-quality bonus must be exactly 0 in that case and strictly
    positive when the gain is > 0 (payload-realistic), and both variants
    must run the full pipeline successfully.
    """
    cfg = load_config(M4_CONFIG_PATH)
    assert cfg.platforms.ugv.config is not None
    base_ugv_cfg = UGVCfg.from_yaml(cfg.platforms.ugv.config)

    equal_sensor_cfg = base_ugv_cfg.model_copy(
        update={"sensor_quality_gain_per_kg": 0.0, "payload_mass_kg": 8.0}
    )
    payload_cfg = base_ugv_cfg.model_copy(
        update={"sensor_quality_gain_per_kg": 0.5, "payload_mass_kg": 8.0}
    )

    equal_sensor_path = _write_ugv_cfg(equal_sensor_cfg, tmp_path, "equal_sensor")
    payload_path = _write_ugv_cfg(payload_cfg, tmp_path, "payload")

    cfg_equal_sensor = _with_ugv_config_path(cfg, equal_sensor_path)
    cfg_payload = _with_ugv_config_path(cfg, payload_path)

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result_equal = run_ugv_survey(cfg_equal_sensor, sm)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result_payload = run_ugv_survey(cfg_payload, sm)

    assert result_equal.operational["sensor_quality"] == 0.0
    assert result_payload.operational["sensor_quality"] > 0.0
    assert result_equal.mission.returned_to_base is True
    assert result_payload.mission.returned_to_base is True


# ---------------------------------------------------------------------------
# run_simulation: full engine dispatch to the UGV-survey path
# ---------------------------------------------------------------------------


def test_run_simulation_m4_ugv_writes_observations_and_standard_tree(tmp_path: Path) -> None:
    cfg = load_config(M4_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    for filename in (
        "resolved_config.yaml",
        "software_environment.txt",
        "manifest.json",
        "replication_metrics.parquet",
        "aggregated_metrics.parquet",
        "scenario_table.parquet",
        "failures.parquet",
        "observations.parquet",
    ):
        assert (output_dir / filename).is_file(), f"missing {filename}"

    for subdir in ("logs", "checkpoints", "figures"):
        assert (output_dir / subdir).is_dir()


def test_run_simulation_m4_ugv_replication_metrics_schema(tmp_path: Path) -> None:
    cfg = load_config(M4_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")

    for col in PROVENANCE_COLUMNS:
        assert col in frame.columns

    for col in (
        "recording_time_s",
        "sensor_hours",
        "energy_wh",
        "distance_m",
        "travel_time_s",
        "settling_time_s",
        "waypoints_visited",
        "waypoints_planned",
        "waypoints_inaccessible",
        "effective_speed_ms",
        "sensor_quality",
        "n_calls",
        "n_detections",
        "observed_richness",
        "true_richness",
    ):
        assert col in frame.columns, f"missing operational/richness column {col}"

    assert len(frame) == cfg.simulation.replications
    assert set(frame["platform"].unique()) == {"ugv"}
    assert set(frame["status"].unique()) == {"completed"}
    assert (frame["observed_richness"] <= frame["true_richness"]).all()


def test_run_simulation_m4_ugv_deterministic(tmp_path: Path) -> None:
    cfg = load_config(M4_CONFIG_PATH)

    dir_a = run_simulation(cfg, tmp_path / "a")
    dir_b = run_simulation(cfg, tmp_path / "b")

    frame_a = (
        read_parquet(dir_a / "replication_metrics.parquet")
        .sort_values(by=["scenario_id", "replication_id"], kind="stable")
        .reset_index(drop=True)
    )
    frame_b = (
        read_parquet(dir_b / "replication_metrics.parquet")
        .sort_values(by=["scenario_id", "replication_id"], kind="stable")
        .reset_index(drop=True)
    )
    assert frame_a.equals(frame_b)

    obs_a = read_parquet(dir_a / "observations.parquet")
    obs_b = read_parquet(dir_b / "observations.parquet")
    assert obs_a.equals(obs_b)


def test_run_simulation_m4_ugv_no_leftover_results_dir() -> None:
    """`run_simulation` with a default `output_dir` writes under
    `cfg.experiment.output_dir`; clean up any such directory this test run
    creates so the repository working tree is not polluted.
    """
    cfg = load_config(M4_CONFIG_PATH)
    try:
        run_simulation(cfg)
    finally:
        _cleanup_results(cfg.experiment.output_dir)


# ---------------------------------------------------------------------------
# Regression guard: smoke.yaml (stub), m2_static.yaml (static), and
# m3_uav.yaml (uav) unaffected
# ---------------------------------------------------------------------------


def test_run_simulation_smoke_stub_path_unchanged(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert set(frame["platform"].unique()) == {"static", "uav", "ugv"}
    assert not (output_dir / "observations.parquet").is_file()


def test_run_simulation_m2_static_path_unchanged(tmp_path: Path) -> None:
    cfg = load_config(M2_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert set(frame["platform"].unique()) == {"static"}
    assert (output_dir / "observations.parquet").is_file()


def test_run_simulation_m3_uav_path_unchanged(tmp_path: Path) -> None:
    cfg = load_config(M3_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert set(frame["platform"].unique()) == {"uav"}
    assert (output_dir / "observations.parquet").is_file()

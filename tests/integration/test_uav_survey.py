"""Integration tests for the Milestone-3 UAV-survey pipeline.

Exercises `forest_acoustics.simulation.uav_survey.run_uav_survey` directly
(one replication) and via the full `run_simulation` engine dispatch (using
`configs/experiments/m3_uav.yaml`), plus regression checks that the
Milestone-1 stub path (`configs/experiments/smoke.yaml`) and the Milestone-2
static-survey path (`configs/experiments/m2_static.yaml`) still work
unchanged now that a third dispatch branch exists.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from forest_acoustics.config import UAVCfg, load_config
from forest_acoustics.io import PROVENANCE_COLUMNS, read_parquet
from forest_acoustics.platforms import self_noise_db
from forest_acoustics.simulation.engine import run_simulation
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.uav_survey import build_uav_observation_rows, run_uav_survey

M3_CONFIG_PATH = "configs/experiments/m3_uav.yaml"
M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"
SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"


def _cleanup_results(output_dir: str) -> None:
    path = Path(output_dir)
    if path.exists():
        shutil.rmtree(path)


# ---------------------------------------------------------------------------
# run_uav_survey: one replication
# ---------------------------------------------------------------------------


def test_run_uav_survey_shapes_and_ranges() -> None:
    cfg = load_config(M3_CONFIG_PATH)
    assert cfg.platforms.uav.config is not None
    uav_cfg = UAVCfg.from_yaml(cfg.platforms.uav.config)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)

    result = run_uav_survey(cfg, sm)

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
    assert result.mission.waypoints_visited <= result.mission.waypoints_planned
    assert result.mission.waypoints_planned == uav_cfg.n_waypoints
    assert result.mission.waypoints_visited <= uav_cfg.n_waypoints

    assert result.n_detections <= result.n_calls
    assert result.n_calls >= 0
    assert result.n_detections >= 0


def test_run_uav_survey_deterministic() -> None:
    cfg = load_config(M3_CONFIG_PATH)

    result_a = run_uav_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_uav_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert np.array_equal(result_a.detection_history.y, result_b.detection_history.y)
    assert result_a.n_detections == result_b.n_detections
    assert result_a.n_calls == result_b.n_calls
    assert np.array_equal(result_a.z_true, result_b.z_true)
    assert result_a.mission == result_b.mission


def test_run_uav_survey_disturbance_reduces_or_maintains_detections() -> None:
    """Higher suppression amplitude can only thin calls, never add them, so
    (holding every other stream identical) full-amplitude suppression must
    yield no more detections than zero-amplitude suppression. This is a loose
    (``<=``, not strict) comparison: both configurations must at least run
    without error, and the ordering direction is the scientifically required
    invariant (CLAUDE.md "zero disturbance amplitude leaves calling
    unchanged" / disturbance can only suppress, not increase, calls here).
    """
    cfg = load_config(M3_CONFIG_PATH)
    zero_cfg = cfg.model_copy(
        update={"disturbance": cfg.disturbance.model_copy(update={"suppression_amplitude": 0.0})}
    )
    high_cfg = cfg.model_copy(
        update={"disturbance": cfg.disturbance.model_copy(update={"suppression_amplitude": 1.0})}
    )

    result_zero = run_uav_survey(zero_cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_high = run_uav_survey(high_cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert result_high.n_detections <= result_zero.n_detections
    assert result_zero.n_calls == result_high.n_calls


def test_self_noise_hover_exceeds_landed() -> None:
    """Sanity check on mode-dependent UAV self-noise (direct `platforms` call,
    no survey pipeline needed): the default config's hover self-noise must
    exceed its landed self-noise, per the fixture's own values
    (`self_noise_hover_db=55.0 > self_noise_landed_db=25.0`).
    """
    uav_cfg = UAVCfg.from_yaml("configs/platforms/uav_default.yaml")
    hover_db = self_noise_db(uav_cfg, "hover")
    landed_db = self_noise_db(uav_cfg, "landed")
    assert hover_db > landed_db


def test_build_uav_observation_rows_shape_and_fields() -> None:
    cfg = load_config(M3_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_uav_survey(cfg, sm)

    rows = build_uav_observation_rows(result)

    dh = result.detection_history
    expected_n_rows = dh.n_species * dh.n_sites * dh.n_occasions
    assert len(rows) == expected_n_rows
    # The UAV now flies repeated sorties across the calendar window (see
    # forest_acoustics.simulation.sortie), so the detection history has one
    # occasion per sortie (K >= 1), not the single-pass K == 1.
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
# run_simulation: full engine dispatch to the UAV-survey path
# ---------------------------------------------------------------------------


def test_run_simulation_m3_uav_writes_observations_and_standard_tree(tmp_path: Path) -> None:
    cfg = load_config(M3_CONFIG_PATH)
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


def test_run_simulation_m3_uav_replication_metrics_schema(tmp_path: Path) -> None:
    cfg = load_config(M3_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")

    for col in PROVENANCE_COLUMNS:
        assert col in frame.columns

    for col in (
        "recording_time_s",
        "sensor_hours",
        "energy_wh",
        "distance_m",
        "flight_time_s",
        "waypoints_visited",
        "waypoints_planned",
        "n_calls",
        "n_detections",
        "observed_richness",
        "true_richness",
    ):
        assert col in frame.columns, f"missing operational/richness column {col}"

    assert len(frame) == cfg.simulation.replications
    assert set(frame["platform"].unique()) == {"uav"}
    assert set(frame["status"].unique()) == {"completed"}
    assert (frame["observed_richness"] <= frame["true_richness"]).all()


def test_run_simulation_m3_uav_deterministic(tmp_path: Path) -> None:
    cfg = load_config(M3_CONFIG_PATH)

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


def test_run_simulation_m3_uav_no_leftover_results_dir() -> None:
    """`run_simulation` with a default `output_dir` writes under
    `cfg.experiment.output_dir`; clean up any such directory this test run
    creates so the repository working tree is not polluted.
    """
    cfg = load_config(M3_CONFIG_PATH)
    try:
        run_simulation(cfg)
    finally:
        _cleanup_results(cfg.experiment.output_dir)


# ---------------------------------------------------------------------------
# Regression guard: smoke.yaml (stub) and m2_static.yaml (static) unaffected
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

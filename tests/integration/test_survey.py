"""Integration tests for the Milestone-2 static-survey pipeline.

Exercises `forest_acoustics.simulation.survey.run_static_survey` directly
(one replication) and via the full `run_simulation` engine dispatch (using
`configs/experiments/m2_static.yaml`), plus a regression check that the
Milestone-1 stub path (`configs/experiments/smoke.yaml`) still works
unchanged.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from forest_acoustics.config import load_config
from forest_acoustics.io import PROVENANCE_COLUMNS, read_parquet
from forest_acoustics.simulation.engine import run_simulation
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.survey import build_observation_rows, run_static_survey

M2_CONFIG_PATH = "configs/experiments/m2_static.yaml"
SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"


def _cleanup_results(output_dir: str) -> None:
    path = Path(output_dir)
    if path.exists():
        shutil.rmtree(path)


# ---------------------------------------------------------------------------
# run_static_survey: one replication
# ---------------------------------------------------------------------------


def test_run_static_survey_shapes_and_ranges() -> None:
    cfg = load_config(M2_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)

    result = run_static_survey(cfg, sm)

    dh = result.detection_history
    n_species = len(result.species_ids)
    n_sites = result.layout.n_sites
    n_occasions = result.schedule.n_occasions

    assert dh.y.shape == (n_species, n_sites, n_occasions)
    assert result.z_true.shape == (n_species, n_sites)
    assert result.psi_true.shape == (n_species, n_sites)

    assert set(np.unique(dh.y)).issubset({0, 1})
    assert dh.z_true.dtype == np.bool_
    assert np.all((result.psi_true >= 0.0) & (result.psi_true <= 1.0))

    assert result.n_detections <= result.n_calls
    assert result.n_calls >= 0
    assert result.n_detections >= 0


def test_run_static_survey_deterministic() -> None:
    cfg = load_config(M2_CONFIG_PATH)

    result_a = run_static_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    result_b = run_static_survey(cfg, SeedManager(cfg.simulation.master_seed).replication(0))

    assert np.array_equal(result_a.detection_history.y, result_b.detection_history.y)
    assert result_a.n_detections == result_b.n_detections
    assert result_a.n_calls == result_b.n_calls
    assert np.array_equal(result_a.z_true, result_b.z_true)


def test_run_static_survey_occupancy_sanity() -> None:
    """A guaranteed-occupied, loud, low-frequency guild should be detected
    at least somewhere, and observed richness must never exceed true
    richness (a species can only be "observed" if it is truly present
    somewhere, since detections are drawn from real calls emitted by
    occupied sites).
    """
    cfg = load_config(M2_CONFIG_PATH)
    species_path = cfg.community.species_config
    assert species_path is not None
    from forest_acoustics.config import SpeciesConfig

    species = SpeciesConfig.from_yaml(species_path)
    # Sanity on the fixture community: at least one guild should have a very
    # high occupancy probability and a loud, easily detectable call so this
    # test is not vacuous.
    assert any(g.occupancy.intercept_logit > 0.5 for g in species.guilds)

    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_static_survey(cfg, sm)

    assert result.n_calls > 0, "expected at least some calls in a full-day M2 survey"
    assert result.n_detections > 0, "expected at least one detection given loud, common guilds"

    observed_richness = int(np.count_nonzero(result.detection_history.y.sum(axis=(1, 2)) > 0))
    true_richness = int(np.count_nonzero(result.z_true.sum(axis=1) > 0))
    assert observed_richness <= true_richness


def test_build_observation_rows_shape_and_fields() -> None:
    cfg = load_config(M2_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    result = run_static_survey(cfg, sm)

    rows = build_observation_rows(result)

    dh = result.detection_history
    expected_n_rows = dh.n_species * dh.n_sites * dh.n_occasions
    assert len(rows) == expected_n_rows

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
# run_simulation: full engine dispatch to the static-survey path
# ---------------------------------------------------------------------------


def test_run_simulation_m2_static_writes_observations_and_standard_tree(tmp_path: Path) -> None:
    cfg = load_config(M2_CONFIG_PATH)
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


def test_run_simulation_m2_static_replication_metrics_schema(tmp_path: Path) -> None:
    cfg = load_config(M2_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")

    for col in PROVENANCE_COLUMNS:
        assert col in frame.columns

    for col in (
        "recording_time_s",
        "sensor_hours",
        "energy_wh",
        "data_gb",
        "n_sites",
        "n_occasions",
        "n_calls",
        "n_detections",
        "observed_richness",
        "true_richness",
    ):
        assert col in frame.columns, f"missing operational/richness column {col}"

    assert len(frame) == cfg.simulation.replications
    assert set(frame["platform"].unique()) == {"static"}
    assert set(frame["status"].unique()) == {"completed"}
    assert (frame["observed_richness"] <= frame["true_richness"]).all()


def test_run_simulation_m2_static_deterministic(tmp_path: Path) -> None:
    cfg = load_config(M2_CONFIG_PATH)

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


def test_run_simulation_m2_static_no_leftover_results_dir() -> None:
    """`run_simulation` with a default `output_dir` writes under
    `cfg.experiment.output_dir`; clean up any such directory this test run
    creates so the repository working tree is not polluted.
    """
    cfg = load_config(M2_CONFIG_PATH)
    try:
        run_simulation(cfg)
    finally:
        _cleanup_results(cfg.experiment.output_dir)


# ---------------------------------------------------------------------------
# smoke.yaml: Milestone-1 stub path must still work unchanged
# ---------------------------------------------------------------------------


def test_run_simulation_smoke_stub_path_unchanged(tmp_path: Path) -> None:
    cfg = load_config(SMOKE_CONFIG_PATH)
    output_dir = run_simulation(cfg, tmp_path / "a")

    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert set(frame["platform"].unique()) == {"static", "uav", "ugv"}
    assert not (output_dir / "observations.parquet").is_file()

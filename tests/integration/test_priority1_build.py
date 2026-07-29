"""Tests for the Priority-1 execution build: temporal/sensor/budget factors,
the 216-cell manifest, matrix ids, and parallel-runner determinism.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forest_acoustics.config import (
    SpeciesConfig,
    StaticStationCfg,
    UAVCfg,
    UGVCfg,
    load_config,
)
from forest_acoustics.ecology import generate_calls
from forest_acoustics.experiments import (
    assign_priority_ids,
    generate_scenarios,
    load_experiment_manifest,
    run_experiment,
)
from forest_acoustics.io import read_parquet
from forest_acoustics.platforms.budget import (
    apply_sensor_regime,
    matched_cost_count,
    prepare_platform_cfg,
)

_P1 = "configs/experiments/priority1_full.yaml"


def test_config_knob_defaults_preserve_behavior() -> None:
    cfg = load_config("configs/experiments/m2_static.yaml")
    assert cfg.community.temporal_regime == "common"
    assert cfg.experiment.sensor_regime == "payload"


def test_temporal_rare_reduces_calls() -> None:
    from forest_acoustics.simulation.records import SourcePopulation

    species = SpeciesConfig.from_yaml("configs/species/balanced.yaml")
    # A minimal source population: one caller per guild at the origin.
    n = len(species.guilds)
    sp = SourcePopulation(
        species_index=np.arange(n),
        source_id=np.arange(n),
        site_id=np.zeros(n, dtype=int),
        x_m=np.zeros(n),
        y_m=np.zeros(n),
        z_m=np.zeros(n),
        species_ids=[g.id for g in species.guilds],
    )
    gen = np.random.default_rng(0)
    common = generate_calls(species, sp, 0.0, 86400.0, gen, temporal_regime="common")
    gen = np.random.default_rng(0)
    rare = generate_calls(species, sp, 0.0, 86400.0, gen, temporal_regime="rare")
    assert rare.n_calls < common.n_calls


def test_sensor_regime_equal_zeros_ugv_payload() -> None:
    ugv = UGVCfg.from_yaml("configs/platforms/ugv_default.yaml")
    equal = apply_sensor_regime("ugv", ugv, "equal")
    assert equal.sensor_quality_gain_per_kg == 0.0
    assert equal.sensor.array_size == 1
    # payload leaves it unchanged
    assert apply_sensor_regime("ugv", ugv, "payload") is ugv


def test_budget_matched_counts_differ_by_platform() -> None:
    scfg = StaticStationCfg.from_yaml("configs/platforms/static_default.yaml")
    ucfg = UAVCfg.from_yaml("configs/platforms/uav_default.yaml")
    gcfg = UGVCfg.from_yaml("configs/platforms/ugv_default.yaml")
    n_static = matched_cost_count("static", scfg)
    n_uav = matched_cost_count("uav", ucfg)
    n_ugv = matched_cost_count("ugv", gcfg)
    # Cheaper units => more of them; the pricey ground robot gets the fewest.
    assert n_static > n_uav > n_ugv >= 1


def test_prepare_platform_cfg_defaults_are_noop() -> None:
    cfg = load_config("configs/experiments/m4_ugv.yaml")  # equal_time, payload
    ugv = UGVCfg.from_yaml("configs/platforms/ugv_default.yaml")
    prepared = prepare_platform_cfg("ugv", ugv, cfg)
    assert prepared == ugv


def test_priority1_manifest_expands_to_648_cells_with_ids() -> None:
    # 3 platform x 3 community x 3 traversability x 3 area x 2 temporal x
    # 2 sensor x 2 budget = 648 cells.
    manifest = load_experiment_manifest(_P1)
    cells = generate_scenarios(manifest)
    assert len(cells) == 648
    order = ["platform", "community", "traversability", "area", "temporal", "sensor", "budget"]
    ids = assign_priority_ids(cells, "P1", order)
    values = set(ids.values())
    assert len(values) == 648
    assert "P1-001" in values and "P1-648" in values


def _with_duration(cfg, duration_s: float):
    return cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"duration_s": duration_s})}
    )


def test_uav_effort_scales_with_calendar_window() -> None:
    """Repeated sorties: a longer calendar window fits more UAV sorties and so
    delivers more sampling occasions and sensor-hours -- the fix that lets an
    `equal_time` budget credit comparable mobile effort against a
    continuously-recording static network."""
    from forest_acoustics.simulation import SeedManager, run_uav_survey

    cfg = load_config("configs/experiments/m3_uav.yaml")
    short = run_uav_survey(_with_duration(cfg, 21600.0), SeedManager(7).replication(0))
    long = run_uav_survey(_with_duration(cfg, 86400.0), SeedManager(7).replication(0))

    assert long.operational["n_sorties"] > short.operational["n_sorties"]
    assert long.operational["sensor_hours"] > short.operational["sensor_hours"]
    assert long.detection_history.n_occasions == int(long.operational["n_passes"])


def test_ugv_effort_scales_with_calendar_window() -> None:
    from forest_acoustics.simulation import SeedManager, run_ugv_survey

    cfg = load_config("configs/experiments/m4_ugv.yaml")
    short = run_ugv_survey(_with_duration(cfg, 20000.0), SeedManager(7).replication(0))
    long = run_ugv_survey(_with_duration(cfg, 86400.0), SeedManager(7).replication(0))

    assert long.operational["n_sorties"] >= short.operational["n_sorties"]
    assert long.operational["sensor_hours"] >= short.operational["sensor_hours"]


def test_parallel_equals_sequential(tmp_path: Path) -> None:
    manifest = load_experiment_manifest("configs/experiments/priority1_pilot.yaml")
    seq = run_experiment(manifest, output_dir=tmp_path / "seq", jobs=1)
    par = run_experiment(manifest, output_dir=tmp_path / "par", jobs=3)
    seq_cells = sorted(p.name for p in (seq / "cells").iterdir())
    par_cells = sorted(p.name for p in (par / "cells").iterdir())
    assert seq_cells == par_cells
    for cid in seq_cells:
        a = read_parquet(seq / "cells" / cid / "replication_metrics.parquet")
        b = read_parquet(par / "cells" / cid / "replication_metrics.parquet")
        assert a.equals(b)

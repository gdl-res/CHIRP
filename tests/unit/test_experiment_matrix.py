"""Unit tests for the Milestone-5 experiment manifest and scenario matrix.

Covers `forest_acoustics.config.ExperimentManifest` (schema validation,
`from_yaml`) and `forest_acoustics.experiments.matrix` (`ScenarioCell`,
`generate_scenarios`, `scenario_factor_columns`), including an end-to-end
check of the `configs/experiments/priority1_pilot.yaml` pilot manifest and a
smoke run of one resulting cell through `run_simulation`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pydantic
import pytest

from forest_acoustics.config import BudgetType, ExperimentManifest
from forest_acoustics.experiments import (
    ScenarioCell,
    generate_scenarios,
    load_experiment_manifest,
    scenario_factor_columns,
)
from forest_acoustics.io import read_parquet
from forest_acoustics.simulation.engine import run_simulation

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PILOT_MANIFEST_PATH = _REPO_ROOT / "configs" / "experiments" / "priority1_pilot.yaml"


def _minimal_manifest_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "name": "tiny",
        # Unlike pilot_base.yaml (which disables every platform, expecting a
        # `platform` factor to re-enable exactly one), m2_static.yaml already
        # enables the static platform, so these minimal schema-only
        # manifests validate without needing a `platform` factor of their
        # own.
        "base_config": "configs/experiments/m2_static.yaml",
        "output_dir": "results/tiny",
        "replications": 1,
        "factors": {"a": ["x", "y"]},
        "levels": {"a": {"x": {"experiment": {"budget_type": "equal_time"}}, "y": {}}},
    }
    kwargs.update(overrides)
    return kwargs


# ---------------------------------------------------------------------------
# ExperimentManifest schema
# ---------------------------------------------------------------------------


def test_manifest_loads_from_priority1_pilot_yaml() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    assert manifest.name == "priority1_pilot"
    assert manifest.replications == 2
    assert manifest.master_seed == 20260727
    assert set(manifest.factors.keys()) == {"platform", "traversability", "budget"}
    assert manifest.factors["platform"] == ["static", "uav", "ugv"]
    assert manifest.factors["traversability"] == ["high", "low"]
    assert manifest.factors["budget"] == ["equal_time", "equal_cost"]


def test_manifest_rejects_factor_with_no_levels_entry() -> None:
    kwargs = _minimal_manifest_kwargs(
        factors={"a": ["x"], "b": ["x"]},
        levels={"a": {"x": {}}},  # no "b" entry
    )
    with pytest.raises(pydantic.ValidationError, match="b"):
        ExperimentManifest.model_validate(kwargs)


def test_manifest_rejects_listed_level_missing_from_levels() -> None:
    kwargs = _minimal_manifest_kwargs(
        factors={"a": ["x", "y"]},
        levels={"a": {"x": {}}},  # "y" is listed but not defined
    )
    with pytest.raises(pydantic.ValidationError, match="y"):
        ExperimentManifest.model_validate(kwargs)


def test_manifest_rejects_empty_factors() -> None:
    kwargs = _minimal_manifest_kwargs(factors={}, levels={})
    with pytest.raises(pydantic.ValidationError):
        ExperimentManifest.model_validate(kwargs)


def test_load_experiment_manifest_wraps_from_yaml() -> None:
    manifest = load_experiment_manifest(_PILOT_MANIFEST_PATH)
    assert isinstance(manifest, ExperimentManifest)
    assert manifest.name == "priority1_pilot"


# ---------------------------------------------------------------------------
# generate_scenarios: the pilot 3x2x2 matrix
# ---------------------------------------------------------------------------


def test_generate_scenarios_returns_12_cells_for_pilot() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    assert len(cells) == 12
    assert all(isinstance(cell, ScenarioCell) for cell in cells)


def test_generate_scenarios_scenario_ids_unique_and_stable() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cells_a = generate_scenarios(manifest)
    cells_b = generate_scenarios(manifest)

    ids_a = [cell.scenario_id for cell in cells_a]
    ids_b = [cell.scenario_id for cell in cells_b]
    assert len(set(ids_a)) == 12
    assert ids_a == ids_b


def test_scenario_id_stable_regardless_of_factor_levels_dict_order() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    cell = cells[0]

    # Python dicts already compare equal regardless of insertion order, so
    # this checks the actual guarantee: `_scenario_id` hashes a *sorted-key*
    # JSON serialization, so a dict built with reversed insertion order (a
    # different iteration order, `dict.items()`-wise) must still hash to the
    # same id.
    reordered = dict(reversed(list(cell.factor_levels.items())))
    assert list(reordered.items()) != list(cell.factor_levels.items())

    from forest_acoustics.experiments.matrix import _scenario_id

    assert _scenario_id(reordered) == _scenario_id(cell.factor_levels) == cell.scenario_id


def test_generate_scenarios_covers_full_cartesian_product() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cells = generate_scenarios(manifest)

    seen = {
        (
            cell.factor_levels["platform"],
            cell.factor_levels["traversability"],
            cell.factor_levels["budget"],
        )
        for cell in cells
    }
    expected = {
        (p, t, b)
        for p in ("static", "uav", "ugv")
        for t in ("high", "low")
        for b in ("equal_time", "equal_cost")
    }
    assert seen == expected


def test_generate_scenarios_cells_have_correct_config() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cells = generate_scenarios(manifest)

    for cell in cells:
        cfg = cell.config
        platform = cell.factor_levels["platform"]

        assert cfg.platforms.static.enabled == (platform == "static")
        assert cfg.platforms.uav.enabled == (platform == "uav")
        assert cfg.platforms.ugv.enabled == (platform == "ugv")

        enabled = [
            name
            for name, p in (
                ("static", cfg.platforms.static),
                ("uav", cfg.platforms.uav),
                ("ugv", cfg.platforms.ugv),
            )
            if p.enabled
        ]
        assert enabled == [platform]

        expected_budget = BudgetType(cell.factor_levels["budget"])
        assert cfg.experiment.budget_type == expected_budget

        assert cfg.environment.traversability_params is not None
        if cell.factor_levels["traversability"] == "high":
            assert cfg.environment.traversability_params.intercept == 3.0
            assert cfg.environment.traversability_params.passable_threshold == 0.4
        else:
            assert cfg.environment.traversability_params.intercept == 1.8
            assert cfg.environment.traversability_params.passable_threshold == 0.55

        assert cfg.simulation.replications == manifest.replications
        assert cfg.simulation.master_seed == manifest.master_seed


def test_generate_scenarios_raises_clear_error_for_invalid_cell() -> None:
    kwargs = _minimal_manifest_kwargs(
        base_config="configs/experiments/pilot_base.yaml",
        factors={"bad": ["broken"]},
        levels={"bad": {"broken": {"environment": {"resolution_m": -1.0}}}},
    )
    manifest = ExperimentManifest.model_validate(kwargs)
    with pytest.raises(ValueError, match="broken"):
        generate_scenarios(manifest)


# ---------------------------------------------------------------------------
# Deep-merge precedence
# ---------------------------------------------------------------------------


def test_later_factor_overrides_earlier_on_shared_key() -> None:
    kwargs = _minimal_manifest_kwargs(
        factors={"first": ["only"], "second": ["only"]},
        levels={
            "first": {"only": {"experiment": {"budget_type": "equal_time"}}},
            "second": {"only": {"experiment": {"budget_type": "equal_cost"}}},
        },
    )
    manifest = ExperimentManifest.model_validate(kwargs)
    cells = generate_scenarios(manifest)
    assert len(cells) == 1
    # "second" is listed after "first", so its override of the shared
    # `experiment.budget_type` key must win.
    assert cells[0].config.experiment.budget_type == BudgetType.equal_cost


# ---------------------------------------------------------------------------
# scenario_factor_columns
# ---------------------------------------------------------------------------


def test_scenario_factor_columns() -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cell = generate_scenarios(manifest)[0]

    columns = scenario_factor_columns(cell)
    assert columns["scenario_id"] == cell.scenario_id
    assert columns["factor_platform"] == cell.factor_levels["platform"]
    assert columns["factor_traversability"] == cell.factor_levels["traversability"]
    assert columns["factor_budget"] == cell.factor_levels["budget"]
    assert set(columns.keys()) == {
        "scenario_id",
        # Corrective-plan section 19 schema addition: identifies the set of cells
        # that differ only in platform and therefore share one latent truth.
        "comparison_group_id",
        "factor_platform",
        "factor_traversability",
        "factor_budget",
    }


# ---------------------------------------------------------------------------
# Integration-ish smoke: one cell actually runs through run_simulation
# ---------------------------------------------------------------------------


def test_one_pilot_cell_runs_via_run_simulation(tmp_path: Path) -> None:
    manifest = ExperimentManifest.from_yaml(_PILOT_MANIFEST_PATH)
    cells = generate_scenarios(manifest)
    static_cell = next(cell for cell in cells if cell.factor_levels["platform"] == "static")

    output_dir = run_simulation(static_cell.config, tmp_path / "c")

    assert (output_dir / "replication_metrics.parquet").is_file()
    frame = read_parquet(output_dir / "replication_metrics.parquet")
    assert len(frame) > 0

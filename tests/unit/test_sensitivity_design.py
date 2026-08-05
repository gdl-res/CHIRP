"""Tests for the platform-sensitivity programme's design and analysis helpers.

The design module is the single definition of the factor grids that both the
manifest generator and the analysis code consume, so an error in it produces a
programme that runs cleanly and measures the wrong thing. These tests pin the
claims the written analysis makes about it: that the payload axis really does
span equal-quality sensor to the nominal array, that the contexts are the ones
the plan documents, and that the feasibility convention behaves as stated.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

pytest.importorskip("yaml")

from sensitivity import design  # noqa: E402
from sensitivity.core import effective_metric, feasibility_table  # noqa: E402

from forest_acoustics.config.models import UGVCfg  # noqa: E402


def test_payload_zero_is_an_equal_quality_single_microphone() -> None:
    override = design.payload_sensor_override(0.0)
    assert override["sensor"]["self_noise_db"] == 20.0
    assert override["sensor"]["array_gain_db"] == 0.0
    assert override["sensor"]["array_size"] == 1
    assert override["sensor_quality_gain_per_kg"] == 0.0


def test_payload_one_reproduces_the_nominal_array() -> None:
    """The axis's upper anchor must be the platform the manuscript names."""
    array = UGVCfg.from_yaml(design.UGV_ARRAY_YAML)
    override = design.payload_sensor_override(1.0)
    assert override["sensor"]["self_noise_db"] == array.sensor.self_noise_db
    assert override["sensor"]["array_gain_db"] == array.sensor.array_gain_db
    assert override["sensor"]["array_size"] == array.sensor.array_size
    assert override["sensor_quality_gain_per_kg"] == array.sensor_quality_gain_per_kg


def test_payload_axis_is_monotone_in_sensing_advantage() -> None:
    noise = [design.payload_sensor_override(w)["sensor"]["self_noise_db"]
             for w in design.PAYLOAD_WEIGHTS]
    gain = [design.payload_sensor_override(w)["sensor"]["array_gain_db"]
            for w in design.PAYLOAD_WEIGHTS]
    assert noise == sorted(noise, reverse=True)
    assert gain == sorted(gain)


def test_payload_override_never_moves_payload_mass() -> None:
    """Mass drives speed and power, so moving it would confound the sweep."""
    for weight in design.PAYLOAD_WEIGHTS:
        assert "payload_mass_kg" not in design.payload_sensor_override(weight)


def test_static_effort_levels_are_distinct_station_counts() -> None:
    counts = {
        round(design.STATIC_NOMINAL_STATIONS * m)
        for m in design.STATIC_EFFORT_MULTIPLIERS
    }
    assert len(counts) == len(design.STATIC_EFFORT_MULTIPLIERS)


def test_uav_noise_levels_move_every_mode_together() -> None:
    """The mode ordering (transit loudest, landed quietest) must be preserved."""
    for offset in design.UAV_NOISE_OFFSETS_DB:
        level = design.UAV_NOISE_LEVELS[design.level_name("noise", offset)]
        overrides = level["platforms"]["uav"]["overrides"]
        assert overrides["self_noise_transit_db"] > overrides["self_noise_hover_db"]
        assert overrides["self_noise_hover_db"] > overrides["self_noise_landed_db"]
        assert (
            overrides["self_noise_hover_db"]
            == design.UAV_NOMINAL_NOISE_DB["hover"] + offset
        )


def test_analysis1_contexts_cover_the_required_conditions() -> None:
    """The specification's Stage-A requirement, checked rather than asserted."""
    attributes = [design.CONTEXT_ATTRIBUTES[c] for c in design.CTX_A9]
    assert {a["community"] for a in attributes} == {"balanced", "cryptic"}
    assert {a["temporal"] for a in attributes} == {"common", "rare"}
    assert {a["area"] for a in attributes} == {"small", "large"}
    assert {"high", "low"} <= {a["traversability"] for a in attributes}
    assert {a["budget"] for a in attributes} == {
        "equal_calendar_time", "equal_total_cost", "equal_human_labor"
    }


def test_attrition_contexts_are_a_subset_of_analysis1() -> None:
    """So the 1-day attrition runs share truth blocks rather than making new ones."""
    assert set(design.CTX_ATTR3) <= set(design.CTX_A9)
    assert set(design.CTX_ATTR_D30) <= set(design.CTX_ATTR3)


def test_stress_contexts_use_a_capped_budget() -> None:
    """A tight resource preset binds nothing under the uncapped budget."""
    for name in design.CTX_STRESS:
        assert design.CONTEXT_ATTRIBUTES[name]["budget"] != "equal_calendar_time"


def test_propagation_grid_runs_zero_attenuation_once() -> None:
    """The two path formulations are identical at zero; the row must count once."""
    levels = design.PROPAGATION_LEVELS
    zeros = [
        name
        for name, override in levels.items()
        if override["acoustics"]["veg_attenuation_db_per_m"] == 0.0
    ]
    assert zeros == ["veg0_shared"]
    expected = 1 + len(design.PATH_MODELS) * (len(design.PROPAGATION_MAGNITUDES) - 1)
    assert len(levels) == expected


def test_platform_levels_leave_room_for_a_sweep_override() -> None:
    """A platform level must not carry `overrides`, or a sweep would clobber it."""
    for level in design.PLATFORM_LEVELS.values():
        for platform in level["platforms"].values():
            assert "overrides" not in platform


def _feasibility_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "factor_platform": ["ugv"] * 4,
            "factor_context": ["stress"] * 4,
            "truth_id": ["t1", "t2", "t3", "t4"],
            "status": ["completed", "completed", "infeasible", "failed"],
            "support_richness_recall": [0.8, 0.6, float("nan"), float("nan")],
            "false_absence_rate": [0.2, 0.4, float("nan"), float("nan")],
            "infeasible_reason": ["", "", "no reachable site", ""],
        }
    )


def test_feasibility_excludes_computational_failure_from_the_denominator() -> None:
    """A software failure is not evidence about the platform."""
    table = feasibility_table(
        _feasibility_frame(),
        cell_columns=["factor_context"],
        metrics=("support_richness_recall",),
    )
    row = table.iloc[0]
    assert row["n_replications"] == 4
    assert row["n_failed"] == 1
    assert row["n_infeasible"] == 1
    # 2 completed out of 3 attempted, the failed run having left the denominator.
    assert row["p_feasible"] == pytest.approx(2.0 / 3.0)
    assert row["support_richness_recall__n"] == 2
    assert row["support_richness_recall__conditional_mean"] == pytest.approx(0.7)


def test_effective_metric_scores_an_infeasible_mission_as_no_information() -> None:
    frame = _feasibility_frame()
    recall = effective_metric(frame, "support_richness_recall", higher_is_better=True)
    assert list(recall) == [0.8, 0.6, 0.0, 0.0]

    far = effective_metric(frame, "false_absence_rate", higher_is_better=False)
    assert list(far) == pytest.approx([0.2, 0.4, 1.0, 1.0])


def test_manifest_generator_is_importable_and_declares_its_families() -> None:
    """The generator and the pre-flight validator must agree on family membership."""
    spec = importlib.util.spec_from_file_location(
        "validate_sensitivity_manifests", _SCRIPTS / "validate_sensitivity_manifests.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    swept = {name for sweeps in module.FAMILIES.values() for name in sweeps}
    assert "sens_a1_uav_noise_dwell" in swept
    assert set(module.FAMILIES) | swept | set(module.SELF_CONTAINED) == {
        path.stem
        for path in (_REPO_ROOT / "configs" / "experiments").glob("sens_a*.yaml")
    }

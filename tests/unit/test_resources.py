"""Realized cost/labour accounting (corrective plan sections 9.1-9.4).

These pin the *structure* of the model -- which quantities each platform is
charged for, and in which direction -- not the exploratory rate magnitudes,
which are placeholders and must not be asserted on.
"""

from __future__ import annotations

import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.platforms.resources import budget_cap, realized_resources


def make_config(budget: str = "equal_calendar_time", **resources: object) -> RunConfig:
    base = {
        "simulation": {"duration_s": 86400, "replications": 1, "master_seed": 1},
        "environment": {"width_m": 1000, "height_m": 1000, "resolution_m": 25},
        "experiment": {
            "science_model_version": "v2",
            "budget_type": budget,
            "resources": resources,
        },
    }
    return RunConfig.model_validate(_deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base))


STATIC_OPS = {"n_stations": 10.0, "nominal_recording_time_s": 3600.0 * 100, "stations_lost": 0.0}
UAV_OPS = {
    "n_sorties": 8.0,
    "flight_time_s": 3600.0 * 4,
    "nominal_recording_time_s": 3600.0 * 2,
}


def test_cost_components_sum_to_total() -> None:
    cfg = make_config()
    cost = realized_resources("static", STATIC_OPS, cfg).cost
    assert cost.total == pytest.approx(
        cost.capital
        + cost.operation
        + cost.labor
        + cost.transport
        + cost.maintenance
        + cost.attrition
    )


def test_labor_components_sum_to_total() -> None:
    cfg = make_config()
    labor = realized_resources("uav", UAV_OPS, cfg).labor
    assert labor.total_h == pytest.approx(
        labor.setup_h
        + labor.deployment_h
        + labor.supervision_h
        + labor.service_h
        + labor.recovery_h
        + labor.retrieval_h
    )


def test_more_stations_cost_more() -> None:
    """Static resource use scales with the number of *sites*."""
    cfg = make_config()
    few = realized_resources("static", {**STATIC_OPS, "n_stations": 5.0}, cfg)
    many = realized_resources("static", {**STATIC_OPS, "n_stations": 50.0}, cfg)
    assert many.cost.total > few.cost.total
    assert many.labor.total_h > few.labor.total_h


def test_more_sorties_cost_more_labor() -> None:
    """The legacy defect: repeated mobile sorties must not be free.

    Under the legacy `equal_labor` proxy mobile labour was not charged at all,
    so this comparison was an equality.
    """
    cfg = make_config()
    few = realized_resources("uav", {**UAV_OPS, "n_sorties": 2.0}, cfg)
    many = realized_resources("uav", {**UAV_OPS, "n_sorties": 40.0}, cfg)
    assert many.labor.total_h > few.labor.total_h
    assert many.cost.total > few.cost.total


def test_longer_active_time_raises_supervision_labor() -> None:
    cfg = make_config()
    short = realized_resources("uav", {**UAV_OPS, "flight_time_s": 3600.0}, cfg)
    long = realized_resources("uav", {**UAV_OPS, "flight_time_s": 3600.0 * 20}, cfg)
    assert long.labor.supervision_h > short.labor.supervision_h


def test_static_capital_scales_with_stations_but_mobile_does_not() -> None:
    """One robot is not the same economic unit as one waypoint visit."""
    cfg = make_config()
    static_few = realized_resources("static", {**STATIC_OPS, "n_stations": 5.0}, cfg)
    static_many = realized_resources("static", {**STATIC_OPS, "n_stations": 50.0}, cfg)
    assert static_many.cost.capital > static_few.cost.capital

    uav_few = realized_resources("uav", {**UAV_OPS, "n_sorties": 2.0}, cfg)
    uav_many = realized_resources("uav", {**UAV_OPS, "n_sorties": 40.0}, cfg)
    assert uav_many.cost.capital == pytest.approx(uav_few.cost.capital)


def test_static_attrition_is_charged() -> None:
    cfg = make_config()
    intact = realized_resources("static", {**STATIC_OPS, "stations_lost": 0.0}, cfg)
    lost = realized_resources("static", {**STATIC_OPS, "stations_lost": 4.0}, cfg)
    assert lost.cost.attrition > intact.cost.attrition
    assert lost.cost.total > intact.cost.total


def test_static_deployment_labor_grows_with_survey_area() -> None:
    """Hand-placing recorders across a bigger landscape costs more walking."""
    small = realized_resources("static", STATIC_OPS, make_config())
    big_cfg = make_config()
    big_cfg = big_cfg.model_copy(
        update={"environment": big_cfg.environment.model_copy(update={"width_m": 8000.0})}
    )
    big = realized_resources("static", STATIC_OPS, big_cfg)
    assert big.labor.deployment_h > small.labor.deployment_h


def test_mobile_labor_does_not_grow_with_survey_area() -> None:
    """A platform that reaches its own sites pays no on-foot access."""
    small = realized_resources("uav", UAV_OPS, make_config())
    big_cfg = make_config()
    big_cfg = big_cfg.model_copy(
        update={"environment": big_cfg.environment.model_copy(update={"width_m": 8000.0})}
    )
    big = realized_resources("uav", UAV_OPS, big_cfg)
    assert big.labor.total_h == pytest.approx(small.labor.total_h)


def test_missing_tallies_are_not_charged() -> None:
    """A platform is not billed for a quantity it does not report."""
    cfg = make_config()
    assert realized_resources("static", {}, cfg).labor.service_h == 0.0


def test_nan_tallies_are_treated_as_zero() -> None:
    cfg = make_config()
    resources = realized_resources("uav", {**UAV_OPS, "travel_time_s": float("nan")}, cfg)
    assert resources.active_time_h == resources.active_time_h  # not NaN


@pytest.mark.parametrize(
    ("budget", "expected"),
    [
        ("equal_total_cost", "cost_total"),
        ("equal_human_labor", "labor_total_h"),
        ("equal_recorded_audio", "recorded_audio_h"),
    ],
)
def test_corrected_budgets_declare_a_cap(budget: str, expected: str) -> None:
    cap = budget_cap(make_config(budget))
    assert cap is not None
    assert cap[0] == expected


@pytest.mark.parametrize(
    "budget", ["equal_calendar_time", "equal_time", "equal_cost", "legacy_cost_proxy"]
)
def test_uncapped_budgets_declare_no_cap(budget: str) -> None:
    """Calendar-time and every legacy proxy impose no realized cap."""
    assert budget_cap(make_config(budget)) is None

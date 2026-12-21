"""Hard budget caps on realized resources (corrective plan section 9.5, Gate 4).

The property that matters is one-sided: a corrected budget run may leave budget
unspent, but it must never report a survey that exceeds its cap without saying
so. These tests pin that, plus the two-lever search that makes it achievable for
mobile platforms.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.platforms.budget_v2 import plan_within_budget
from forest_acoustics.platforms.resources import budget_cap, realized_value
from forest_acoustics.simulation.adapters import get_adapter
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_latent_truth

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}
PLATFORMS = ("static", "uav", "ugv")


def make_config(
    budget: str = "equal_calendar_time",
    *,
    platform_overrides: dict[str, dict] | None = None,
    **resources: object,
) -> RunConfig:
    overrides = platform_overrides or {}
    base = {
        "simulation": {"duration_s": 86400, "replications": 1, "master_seed": 20260803},
        "environment": {"width_m": 600, "height_m": 600, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            name: {"enabled": True, "config": path, "overrides": overrides.get(name)}
            for name, path in PLATFORM_CONFIGS.items()
        },
        "experiment": {
            "science_model_version": "v2",
            "support": {"spacing_m": 150.0},
            "budget_type": budget,
            "resources": resources,
        },
    }
    cfg = RunConfig.model_validate(_deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base))
    validate_config(cfg)
    return cfg


def budgeted(cfg: RunConfig, platform: str):
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    return plan_within_budget(get_adapter(platform), cfg, sm, truth)


@pytest.mark.parametrize("platform", PLATFORMS)
@pytest.mark.parametrize(
    ("budget", "resources"),
    [
        ("equal_total_cost", {"max_cost": 1500.0}),
        ("equal_human_labor", {"max_labor_h": 8.0}),
    ],
)
def test_realized_use_is_within_cap_or_explicitly_infeasible(
    platform: str, budget: str, resources: dict
) -> None:
    """Gate 4's core property, for every platform and every capped budget."""
    cfg = make_config(budget, **resources)
    result = budgeted(cfg, platform)

    cap = budget_cap(cfg)
    assert cap is not None
    quantity, cap_value = cap
    realized = realized_value(result.resources, quantity)

    if result.infeasible_reason is None:
        assert realized <= cap_value
    else:
        # Infeasibility must be *stated*, never expressed as a silent overrun.
        assert result.infeasible_reason


@pytest.mark.parametrize("platform", PLATFORMS)
def test_the_plan_is_priced_for_the_time_it_spends_recording(platform: str) -> None:
    """Recording time must reach the pricing step, not only the report.

    The survey adds `nominal_recording_time_s` to its operational tallies
    *after* `plan_within_budget` has already priced the plan, so the plan has to
    carry it itself. Without that a hovering UAV is billed for transit but not
    for the hours it spends on station, and `realized_recorded_audio_h` -- the
    quantity the `equal_recorded_audio` cap is enforced against -- is zero for
    every platform.
    """
    cfg = make_config()
    result = budgeted(cfg, platform)

    recording_s = result.plan.intervals.recording.total_recording_time_s()
    assert recording_s > 0.0
    assert result.plan.operational["nominal_recording_time_s"] == pytest.approx(recording_s)
    assert result.resources.recorded_audio_h == pytest.approx(recording_s / 3600.0)


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_mobile_active_time_includes_time_spent_recording(platform: str) -> None:
    """A hovering UAV is still flying, and its pilot is still on site."""
    cfg = make_config()
    result = budgeted(cfg, platform)

    recording_h = result.plan.intervals.recording.total_recording_time_s() / 3600.0
    assert result.resources.active_time_h >= recording_h


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_tight_cap_reduces_effort_below_the_request(platform: str) -> None:
    cfg = make_config("equal_human_labor", max_labor_h=6.0)
    result = budgeted(cfg, platform)
    assert result.realized_effort <= result.requested_effort


@pytest.mark.parametrize("platform", PLATFORMS)
def test_an_uncapped_budget_plans_the_native_survey(platform: str) -> None:
    cfg = make_config("equal_calendar_time")
    result = budgeted(cfg, platform)
    assert result.realized_effort == result.requested_effort
    assert result.capped_quantity is None


def test_a_station_count_override_sets_the_effort_the_budget_scans_from() -> None:
    """Static-effort sweeps raise `n_stations`; the cap may then pull it back.

    Under the uncapped budget the requested effort is exactly the overridden
    count. Under a capped one the scan starts from the *overridden* native
    rather than the on-disk default, and may realize less -- which is why such
    a sweep has to be reported against `realized_effort`, not the requested
    level.
    """
    overrides = {"static": {"n_stations": 24}}

    free = budgeted(make_config(platform_overrides=overrides), "static")
    assert free.requested_effort == 24
    assert free.realized_effort == 24

    capped = budgeted(
        make_config("equal_human_labor", platform_overrides=overrides, max_labor_h=6.0),
        "static",
    )
    assert capped.requested_effort == 24
    assert capped.realized_effort <= capped.requested_effort


@pytest.mark.parametrize("platform", PLATFORMS)
def test_an_unreachable_cap_is_infeasible_for_every_platform(platform: str) -> None:
    """No platform may quietly round its way under an impossible cap."""
    cfg = make_config("equal_total_cost", max_cost=1.0)
    result = budgeted(cfg, platform)
    assert result.infeasible_reason is not None
    assert "cap" in result.infeasible_reason


def test_the_pass_lever_rescues_a_uav_that_the_spatial_lever_cannot() -> None:
    """The reason the search needs two levers.

    Cutting a UAV's waypoints shortens each coverage pass, so more passes fit
    the calendar window and the sortie count -- and with it the supervision
    labour -- can *rise*. A spatial-only search therefore declares the UAV
    infeasible at labour caps it can comfortably meet by flying fewer passes.
    """
    cfg = make_config("equal_human_labor", max_labor_h=8.0)
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    adapter = get_adapter("uav")

    # Spatial lever alone, at its extreme, overshoots the cap...
    minimal = adapter.plan(cfg, sm, truth, effort=1)
    from forest_acoustics.platforms.resources import realized_resources

    spatial_only = realized_resources("uav", minimal.operational, cfg)
    assert spatial_only.labor.total_h > cfg.experiment.resources.max_labor_h

    # ...while the real search finds a feasible plan.
    result = plan_within_budget(adapter, cfg, sm, truth)
    assert result.infeasible_reason is None
    assert result.resources.labor.total_h <= cfg.experiment.resources.max_labor_h


@pytest.mark.parametrize("platform", ("uav", "ugv"))
def test_the_pass_lever_reduces_passes_not_only_waypoints(platform: str) -> None:
    cfg_free = make_config("equal_calendar_time")
    cfg_tight = make_config("equal_human_labor", max_labor_h=5.0)

    free = budgeted(cfg_free, platform).plan.operational.get("n_passes", 0.0)
    tight = budgeted(cfg_tight, platform).plan.operational.get("n_passes", 0.0)
    assert tight <= free


@pytest.mark.parametrize("platform", PLATFORMS)
def test_a_looser_cap_never_buys_less(platform: str) -> None:
    """Monotone in the right direction, which the search must not invert."""
    tight = budgeted(make_config("equal_human_labor", max_labor_h=6.0), platform)
    loose = budgeted(make_config("equal_human_labor", max_labor_h=60.0), platform)
    assert loose.resources.labor.total_h >= tight.resources.labor.total_h


@pytest.mark.parametrize("platform", PLATFORMS)
def test_recording_never_runs_past_the_survey_window(platform: str) -> None:
    """Corrective plan section 10.2, for both budgeted and native plans."""
    cfg = make_config("equal_human_labor", max_labor_h=10.0)
    result = budgeted(cfg, platform)
    intervals = result.plan.intervals
    if len(intervals):
        assert intervals.active_end_s.max() <= float(cfg.simulation.duration_s)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_budget_search_is_deterministic(platform: str) -> None:
    cfg = make_config("equal_total_cost", max_cost=2000.0)
    first, second = budgeted(cfg, platform), budgeted(cfg, platform)
    assert first.realized_effort == second.realized_effort
    assert first.resources.cost.total == pytest.approx(second.resources.cost.total)


@pytest.mark.parametrize("platform", PLATFORMS)
def test_reported_effort_matches_what_was_planned(platform: str) -> None:
    """`realized_effort` must describe the plan actually returned."""
    cfg = make_config("equal_total_cost", max_cost=2500.0)
    result = budgeted(cfg, platform)
    key = "n_stations" if platform == "static" else "waypoints_planned"
    planned = result.plan.operational.get(key)
    if planned is not None and result.infeasible_reason is None:
        assert planned <= result.realized_effort


def test_legacy_budget_types_are_unaffected_by_the_resource_model() -> None:
    """A legacy manifest must not start being capped.

    `equal_time` is the budget every recorded legacy tier used; changing the
    resource caps must leave its planning identical.
    """
    generous = budgeted(make_config("equal_time", max_cost=1e9), "static")
    stingy = budgeted(make_config("equal_time", max_cost=1.0), "static")
    assert generous.realized_effort == stingy.realized_effort
    assert generous.infeasible_reason is None and stingy.infeasible_reason is None


def test_resources_are_reported_even_when_uncapped() -> None:
    """Accounting is always available; only enforcement is budget-dependent."""
    result = budgeted(make_config("equal_calendar_time"), "uav")
    assert result.resources.cost.total > 0.0
    assert result.resources.labor.total_h > 0.0
    assert np.isnan(result.cap_value)

"""Every swept platform parameter must be reported as it was actually applied.

A sensitivity sweep that silently fails to reach the observation model looks
exactly like a sweep whose parameter has no effect, and the difference matters:
one is a finding, the other is a bug. These tests pin the request -> realized
round trip for all three platforms, including on the infeasible paths, whose
rows the feasibility analysis keeps rather than discards.
"""

from __future__ import annotations

import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _load_yaml_mapping,
    deep_merge,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.adapters import get_adapter
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_latent_truth

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}


def make_config(overrides: dict[str, dict] | None = None, **extra: dict) -> RunConfig:
    per_platform = overrides or {}
    base = {
        "simulation": {"duration_s": 86400, "replications": 1, "master_seed": 20260901},
        "environment": {"width_m": 600, "height_m": 600, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            name: {"enabled": True, "config": path, "overrides": per_platform.get(name)}
            for name, path in PLATFORM_CONFIGS.items()
        },
        "experiment": {
            "science_model_version": "v2",
            "budget_type": "equal_calendar_time",
            "support": {"spacing_m": 150.0},
        },
    }
    merged = deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    merged = deep_merge(merged, dict(extra))
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


def operational(cfg: RunConfig, platform: str) -> dict[str, float]:
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    return get_adapter(platform).plan(cfg, sm, truth).operational


def test_uav_reports_the_noise_and_dwell_it_flew_with() -> None:
    swept = {"uav": {"self_noise_hover_db": 35.0, "self_noise_transit_db": 45.0, "dwell_s": 2400.0}}
    op = operational(make_config(swept), "uav")
    assert op["realized_self_noise_hover_db"] == 35.0
    assert op["realized_self_noise_transit_db"] == 45.0
    assert op["realized_dwell_s"] == 2400.0
    # `hover` is the nominal recording mode, so the hover floor is the one that
    # actually gates detection.
    assert op["realized_self_noise_recording_db"] == 35.0


def test_uav_recording_noise_follows_the_recording_mode() -> None:
    swept = {"uav": {"recording_mode": "landed"}}
    op = operational(make_config(swept), "uav")
    assert op["realized_self_noise_recording_db"] == op["realized_self_noise_landed_db"]


def test_ugv_reports_the_total_sensor_gain_the_detector_applies() -> None:
    """The payload axis moves three parameters; the sum is what detection sees."""
    swept = {
        "ugv": {
            "dwell_s": 3600.0,
            "sensor_quality_gain_per_kg": 0.5,
            "sensor": {"self_noise_db": 14.0, "array_size": 4, "array_gain_db": 9.0},
        }
    }
    op = operational(make_config(swept), "ugv")
    assert op["realized_dwell_s"] == 3600.0
    assert op["realized_sensor_self_noise_db"] == 14.0
    assert op["realized_sensor_array_gain_db"] == 9.0
    # 9 dB array gain + 0.5 dB/kg * 5 kg payload.
    assert op["realized_sensor_gain_db_total"] == pytest.approx(11.5)


def test_ugv_array_gain_is_reported_as_gated_off_at_one_microphone() -> None:
    """`array_gain_db` is inert at `array_size == 1`; the report must say so."""
    swept = {"ugv": {"sensor": {"array_size": 1, "array_gain_db": 9.0}}}
    op = operational(make_config(swept), "ugv")
    assert op["realized_sensor_array_gain_db"] == 0.0
    assert op["realized_sensor_gain_db_total"] == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("platform", "overrides", "column", "expected"),
    [
        ("uav", {"self_noise_hover_db": 35.0}, "realized_self_noise_hover_db", 35.0),
        ("uav", {"dwell_s": 2400.0}, "realized_dwell_s", 2400.0),
        ("ugv", {"dwell_s": 3600.0}, "realized_dwell_s", 3600.0),
        ("static", {"n_stations": 12}, "realized_n_stations", 12.0),
    ],
)
def test_realized_columns_survive_into_the_replication_row(
    platform: str, overrides: dict, column: str, expected: float, tmp_path
) -> None:
    """The adapter reporting a value is not enough — the row schema is a union
    of *named* keys, so a new operational key that is not registered there is
    silently dropped on the way to the parquet table. That failure looks
    exactly like a sweep with no effect, so it is pinned end to end here and
    not only at the adapter boundary.
    """
    from forest_acoustics.io import read_parquet
    from forest_acoustics.simulation.engine import run_simulation

    cfg = make_config({platform: overrides})
    cfg = cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"replications": 1})}
    )
    run_simulation(cfg, tmp_path)
    rows = read_parquet(tmp_path / "replication_metrics.parquet")

    assert column in rows.columns, f"{column} never reached replication_metrics.parquet"
    values = rows.loc[rows["platform"] == platform.removesuffix("_array"), column]
    assert float(values.iloc[0]) == expected


def test_static_reports_the_network_it_was_configured_with() -> None:
    swept = {"static": {"n_stations": 24, "attrition_rate_per_day": 0.05}}
    op = operational(make_config(swept), "static")
    assert op["realized_n_stations"] == 24.0
    assert op["realized_attrition_rate_per_day"] == 0.05


def test_static_reports_its_microphone_array() -> None:
    """Microphone count is a swept parameter, so it has to be reportable."""
    swept = {"static": {"sensor": {"array_size": 4, "array_gain_db": 6.02}}}
    op = operational(make_config(swept), "static")
    assert op["realized_sensor_array_size"] == 4.0
    assert op["realized_sensor_array_gain_db"] == 6.02


def test_static_array_gain_is_reported_as_gated_off_at_one_microphone() -> None:
    swept = {"static": {"sensor": {"array_size": 1, "array_gain_db": 6.02}}}
    op = operational(make_config(swept), "static")
    assert op["realized_sensor_array_gain_db"] == 0.0


def test_static_attrition_experiment_override_reaches_the_report() -> None:
    """The attrition factor is set at experiment level, not in the platform file."""
    cfg = make_config(experiment={"static_attrition_rate_per_day": 0.3})
    assert operational(cfg, "static")["realized_attrition_rate_per_day"] == 0.3


@pytest.mark.parametrize("platform", ["uav", "ugv"])
def test_realized_columns_survive_an_infeasible_plan(platform: str) -> None:
    """Feasibility analysis keeps infeasible rows, so they must carry the sweep."""
    # An impassable landscape strands the UGV; a base-distant, endurance-starved
    # flight strands the UAV.
    swept: dict[str, dict] = {platform: {"dwell_s": 3600.0}}
    extra: dict = {}
    if platform == "ugv":
        extra = {
            "environment": {
                "width_m": 2000,
                "height_m": 2000,
                "traversability_params": {
                    "intercept": 0.0,
                    "passable_threshold": 0.99,
                    "obstacle_density": 0.9,
                },
            }
        }
    else:
        swept[platform]["battery_wh"] = 1.0

    cfg = make_config(swept, **extra)
    plan = None
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    plan = get_adapter(platform).plan(cfg, sm, truth)

    if plan.infeasible_reason is None:
        pytest.skip(f"{platform} remained feasible under this stress configuration")
    assert plan.operational["realized_dwell_s"] == 3600.0


# ---------------------------------------------------------------------------
# Scenario-level parameters: the policy column and vegetation attenuation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("platform", "field", "swept"),
    [
        ("ugv", "route_policy", "random"),
        ("ugv", "route_policy", "stratified"),
        ("uav", "route_policy", "random"),
        ("static", "placement", "random"),
    ],
)
def test_resolved_policy_reflects_platform_overrides(platform: str, field: str, swept: str) -> None:
    """`resolved_policy` must report the policy the run used, not the file's.

    It previously read the platform YAML and ignored
    ``platforms.<p>.overrides``, so a manifest sweeping ``route_policy`` as a
    factor recorded one constant value across every level -- the exact
    distinction the column exists to make. Observed in
    ``results/core_v3/core_d_ugv_opportunity``: all 3240 ``random`` and 540
    ``stratified`` rows reported ``"coverage"``.
    """
    from forest_acoustics.platforms.base import resolved_policy

    default = resolved_policy(make_config(), platform)
    overridden = resolved_policy(make_config({platform: {field: swept}}), platform)

    assert overridden == swept
    assert overridden != default, "the sweep must be distinguishable from the default"


def test_resolved_policy_is_unchanged_without_overrides() -> None:
    """No override means no change -- the file's value still wins."""
    from forest_acoustics.platforms.base import resolved_policy

    cfg = make_config()
    assert resolved_policy(cfg, "ugv") == "coverage"
    assert resolved_policy(cfg, "uav") == "coverage"


@pytest.mark.parametrize("attenuation", [0.0, 0.02, 0.05])
def test_realized_attenuation_reaches_the_replication_row(attenuation: float, tmp_path) -> None:
    """The attenuation sweep must be visible in the output rows.

    Vegetation attenuation is a scenario-level parameter, so unlike the
    platform sweeps it is read straight off the resolved config -- but it needs
    the same audit trail, because a sweep that never reached the propagation
    model looks exactly like one with no effect. Pinned end to end, for the
    same reason the platform sweeps are: the row schema is a union of *named*
    keys, so an unregistered one is silently dropped before the parquet table.
    """
    from forest_acoustics.io import read_parquet
    from forest_acoustics.simulation.engine import run_simulation

    cfg = make_config(acoustics={"veg_attenuation_db_per_m": attenuation})
    cfg = cfg.model_copy(
        update={"simulation": cfg.simulation.model_copy(update={"replications": 1})}
    )
    run_simulation(cfg, tmp_path)
    rows = read_parquet(tmp_path / "replication_metrics.parquet")

    column = "realized_veg_attenuation_db_per_m"
    assert column in rows.columns, f"{column} never reached replication_metrics.parquet"
    assert set(rows[column].astype(float)) == {attenuation}

"""Engine-level wiring of the corrected pipeline (`science_model_version: v2`).

`tests/integration/test_survey_v2.py` pins the pipeline itself. This module
pins the *dispatch*: that `run_simulation` reaches the corrected pipeline, that
it pairs platforms on one latent truth, that the pairing survives being split
across independent cells (which is how the experiment runner executes it), and
that opting out leaves the legacy dispatch untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.engine import run_simulation

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}


def make_config(
    *,
    platforms: tuple[str, ...] = ("static", "uav", "ugv"),
    science_model_version: str = "v2",
    replications: int = 2,
    **overrides: dict,
) -> RunConfig:
    """A small but genuinely multi-platform v2 configuration."""
    base = {
        "simulation": {
            "duration_s": 86400,
            "replications": replications,
            "master_seed": 20260803,
        },
        "environment": {"width_m": 600, "height_m": 600, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            name: {"enabled": name in platforms, "config": path}
            for name, path in PLATFORM_CONFIGS.items()
        },
        "experiment": {
            "science_model_version": science_model_version,
            "support": {"spacing_m": 150.0},
        },
    }
    merged = _deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    merged = _deep_merge(merged, overrides)
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


@pytest.fixture(scope="module")
def v2_run(tmp_path_factory) -> pd.DataFrame:
    """Replication metrics from one three-platform v2 run."""
    out = tmp_path_factory.mktemp("v2_engine")
    cfg = make_config()
    run_simulation(cfg, out)
    return pd.read_parquet(out / "replication_metrics.parquet")


def test_all_enabled_platforms_are_simulated(v2_run: pd.DataFrame) -> None:
    assert sorted(v2_run["platform"].unique()) == ["static", "uav", "ugv"]
    assert len(v2_run) == 3 * 2  # platforms x replications


def test_rows_are_labelled_as_the_corrected_model(v2_run: pd.DataFrame) -> None:
    assert set(v2_run["science_model_version"]) == {"v2"}


def test_platforms_in_one_replication_share_one_truth(v2_run: pd.DataFrame) -> None:
    """Gate 1, at the engine level."""
    per_replication = v2_run.groupby("replication_id")["truth_id"].nunique()
    assert (per_replication == 1).all()


def test_replications_do_not_share_a_truth(v2_run: pd.DataFrame) -> None:
    """The pairing must not have been achieved by freezing the truth entirely."""
    assert v2_run["truth_id"].nunique() == 2


def test_shared_truth_implies_identical_call_totals(v2_run: pd.DataFrame) -> None:
    """The strongest observable consequence of pairing.

    `n_calls` counts the *latent* calls, before any platform observes anything.
    Under the legacy pipelines each platform generated its own animals and so
    its own call total; equality here is what that defect looked like when
    fixed.
    """
    per_replication = v2_run.groupby("replication_id")["n_calls"].nunique()
    assert (per_replication == 1).all()


def test_platforms_still_observe_that_truth_differently(v2_run: pd.DataFrame) -> None:
    """Pairing the truth must not have collapsed the platforms onto one result."""
    assert v2_run.groupby("replication_id")["n_detections"].nunique().eq(3).all()


def test_multi_receiver_detection_is_exercised(v2_run: pd.DataFrame) -> None:
    """Gate 2: a static network's overlapping detection spaces are real.

    Under the site-bound legacy model every call was offered to exactly one
    receiver, so this could not exceed 1.0 by construction.
    """
    static = v2_run[v2_run["platform"] == "static"]
    assert (static["mean_receivers_per_detected_call"] > 1.0).all()


def test_mobile_receivers_detect_one_at_a_time(v2_run: pd.DataFrame) -> None:
    """A single mobile platform is only ever in one place, so it cannot overlap."""
    mobile = v2_run[v2_run["platform"].isin(["uav", "ugv"])]
    assert np.allclose(mobile["mean_receivers_per_detected_call"], 1.0)


def test_stratum_counts_sum_to_detections(v2_run: pd.DataFrame) -> None:
    """The absolute per-stratum counts partition the detections exactly."""
    stratum_cols = [
        "ground_detection_count",
        "understory_detection_count",
        "mid_canopy_detection_count",
        "high_canopy_detection_count",
    ]
    assert np.allclose(v2_run[stratum_cols].sum(axis=1), v2_run["n_detections"])


def test_support_occupancy_rmse_is_a_probability_scale_error(
    v2_run: pd.DataFrame,
) -> None:
    values = v2_run["support_occupancy_rmse"]
    assert values.notna().all()
    assert ((values >= 0.0) & (values <= 1.0)).all()


def test_per_stratum_recall_is_reported_and_bounded(v2_run: pd.DataFrame) -> None:
    """WP6: vertical claims need absolute guild-level support, per stratum."""
    for stratum in ("ground", "understory", "mid_canopy", "high_canopy"):
        recall = v2_run[f"{stratum}_richness_recall"]
        false_absence = v2_run[f"{stratum}_false_absence_rate"]
        finite = recall.notna()
        assert ((recall[finite] >= 0.0) & (recall[finite] <= 1.0)).all()
        # The two are complementary by construction.
        assert np.allclose(recall[finite] + false_absence[finite], 1.0)


def test_localization_is_reported_under_its_proxy_name(v2_run: pd.DataFrame) -> None:
    """The misleading `localization_error_m` must not appear in v2 outputs."""
    assert "localization_capability_proxy_m" in v2_run.columns
    assert "localization_error_m" not in v2_run.columns


def test_resource_accounting_columns_are_present(v2_run: pd.DataFrame) -> None:
    """WP4's realized resources travel with every corrected row."""
    for column in ("realized_cost", "realized_labor_h", "requested_effort", "realized_effort"):
        assert column in v2_run.columns
    assert (v2_run["realized_cost"] > 0).all()


def test_run_is_deterministic(tmp_path) -> None:
    cfg = make_config(replications=1)
    first = pd.read_parquet(
        run_simulation(cfg, tmp_path / "a") / "replication_metrics.parquet"
    )
    second = pd.read_parquet(
        run_simulation(cfg, tmp_path / "b") / "replication_metrics.parquet"
    )
    pd.testing.assert_frame_equal(first, second)


def test_truth_pairs_across_separately_executed_cells(tmp_path) -> None:
    """Gate 1 as the experiment runner actually reaches it.

    The runner gives each cell exactly one enabled platform and runs cells in
    separate processes, so truth cannot be shared in memory -- it is shared by
    `build_latent_truth` being a pure function of the truth-relevant config.
    Three single-platform runs must therefore reproduce the same truth as each
    other, which is what makes cross-cell comparisons paired.
    """
    truth_ids = {}
    call_totals = {}
    for platform in ("static", "uav", "ugv"):
        cfg = make_config(platforms=(platform,), replications=1)
        frame = pd.read_parquet(
            run_simulation(cfg, tmp_path / platform) / "replication_metrics.parquet"
        )
        assert list(frame["platform"].unique()) == [platform]
        truth_ids[platform] = frame["truth_id"].iloc[0]
        call_totals[platform] = frame["n_calls"].iloc[0]

    assert len(set(truth_ids.values())) == 1, truth_ids
    assert len(set(call_totals.values())) == 1, call_totals


def test_legacy_dispatch_is_untouched_by_default(tmp_path) -> None:
    """Omitting the field must keep a config on its exact previous path.

    The legacy static path is identifiable by a column the v2 path does not
    emit (`data_gb`) and by the absence of the v2 provenance column.
    """
    cfg = make_config(science_model_version="legacy_v1", replications=1)
    frame = pd.read_parquet(
        run_simulation(cfg, tmp_path / "legacy") / "replication_metrics.parquet"
    )
    assert list(frame["platform"].unique()) == ["static"]
    assert "data_gb" in frame.columns
    assert "science_model_version" not in frame.columns


def test_v2_dispatch_takes_precedence_over_static(tmp_path) -> None:
    """Same fully-wired config, opposite dispatch, decided only by the flag."""
    cfg = make_config(replications=1)
    frame = pd.read_parquet(
        run_simulation(cfg, tmp_path / "v2") / "replication_metrics.parquet"
    )
    assert "data_gb" not in frame.columns
    assert set(frame["platform"]) == {"static", "uav", "ugv"}

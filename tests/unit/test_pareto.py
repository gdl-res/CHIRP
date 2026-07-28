"""Unit tests for `forest_acoustics.metrics.pareto`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from forest_acoustics.metrics.pareto import (
    DEFAULT_LOSS_WEIGHTS,
    add_composite_loss,
    composite_ecological_loss,
    is_dominated,
    pareto_front,
    ranking_uncertainty,
)

# ---------------------------------------------------------------------------
# composite_ecological_loss
# ---------------------------------------------------------------------------


def test_composite_loss_zero_when_all_error_terms_zero() -> None:
    row = {
        "occupancy_rmse": 0.0,
        "richness_recall": 1.0,
        "vertical_guild_bias": 0.0,
        "habitat_effect_bias": 0.0,
        "false_absence_rate": 0.0,
    }
    assert composite_ecological_loss(row) == 0.0


def test_composite_loss_hand_checked_weighted_sum() -> None:
    row = {
        "occupancy_rmse": 0.2,
        "richness_recall": 0.75,  # error = 0.25
        "vertical_guild_bias": -0.4,  # abs = 0.4
        "habitat_effect_bias": 0.1,  # abs = 0.1
        "false_absence_rate": 0.05,
    }
    weights = {
        "occupancy_rmse": 2.0,
        "richness_error": 1.0,
        "vertical_guild_bias_abs": 0.5,
        "habitat_effect_bias_abs": 1.0,
        "false_absence_rate": 3.0,
    }
    expected = 2.0 * 0.2 + 1.0 * 0.25 + 0.5 * 0.4 + 1.0 * 0.1 + 3.0 * 0.05
    result = composite_ecological_loss(row, weights=weights)
    assert np.isclose(result, expected)


def test_composite_loss_higher_occupancy_rmse_is_worse() -> None:
    base = {
        "occupancy_rmse": 0.1,
        "richness_recall": 0.9,
        "vertical_guild_bias": 0.0,
        "habitat_effect_bias": 0.0,
        "false_absence_rate": 0.0,
    }
    worse = dict(base, occupancy_rmse=0.5)
    assert composite_ecological_loss(worse) > composite_ecological_loss(base)


def test_composite_loss_lower_richness_recall_is_worse() -> None:
    base = {
        "occupancy_rmse": 0.0,
        "richness_recall": 0.9,
        "vertical_guild_bias": 0.0,
        "habitat_effect_bias": 0.0,
        "false_absence_rate": 0.0,
    }
    worse = dict(base, richness_recall=0.4)
    assert composite_ecological_loss(worse) > composite_ecological_loss(base)


def test_composite_loss_handles_mean_suffixed_columns() -> None:
    bare = {
        "occupancy_rmse": 0.2,
        "richness_recall": 0.8,
        "vertical_guild_bias": 0.1,
        "habitat_effect_bias": -0.2,
        "false_absence_rate": 0.05,
    }
    aggregated = {
        "occupancy_rmse_mean": 0.2,
        "richness_recall_mean": 0.8,
        "vertical_guild_bias_mean": 0.1,
        "habitat_effect_bias_mean": -0.2,
        "false_absence_rate_mean": 0.05,
    }
    assert composite_ecological_loss(bare) == composite_ecological_loss(aggregated)


def test_composite_loss_prefers_mean_suffix_when_both_present() -> None:
    row = {
        "occupancy_rmse": 999.0,
        "occupancy_rmse_mean": 0.1,
    }
    weights = {"occupancy_rmse": 1.0}
    assert composite_ecological_loss(row, weights=weights) == 0.1


def test_composite_loss_skips_missing_terms() -> None:
    row = {"occupancy_rmse": 0.3}
    weights = {"occupancy_rmse": 1.0, "richness_error": 5.0}
    # richness_error term has no underlying column -> skipped entirely,
    # not treated as zero-with-full-weight (which would also be 0.3 here,
    # so use a value where the distinction matters).
    assert composite_ecological_loss(row, weights=weights) == 0.3


def test_composite_loss_default_weights_used_when_none() -> None:
    row = {
        "occupancy_rmse": 0.1,
        "richness_recall": 1.0,
        "vertical_guild_bias": 0.0,
        "habitat_effect_bias": 0.0,
        "false_absence_rate": 0.0,
    }
    assert composite_ecological_loss(row) == composite_ecological_loss(
        row, weights=DEFAULT_LOSS_WEIGHTS
    )


def test_composite_loss_accepts_pandas_series() -> None:
    series = pd.Series(
        {
            "occupancy_rmse": 0.2,
            "richness_recall": 0.9,
            "vertical_guild_bias": 0.0,
            "habitat_effect_bias": 0.0,
            "false_absence_rate": 0.0,
        }
    )
    result = composite_ecological_loss(series)
    assert np.isclose(result, 0.2 + 0.1)


# ---------------------------------------------------------------------------
# add_composite_loss
# ---------------------------------------------------------------------------


def test_add_composite_loss_matches_per_row() -> None:
    df = pd.DataFrame(
        [
            {
                "occupancy_rmse": 0.1,
                "richness_recall": 0.9,
                "vertical_guild_bias": 0.2,
                "habitat_effect_bias": -0.1,
                "false_absence_rate": 0.0,
            },
            {
                "occupancy_rmse": 0.4,
                "richness_recall": 0.5,
                "vertical_guild_bias": -0.3,
                "habitat_effect_bias": 0.3,
                "false_absence_rate": 0.1,
            },
        ]
    )
    result = add_composite_loss(df)
    assert "composite_loss" in result.columns
    for i in range(len(df)):
        expected = composite_ecological_loss(df.iloc[i])
        assert np.isclose(result.iloc[i]["composite_loss"], expected)
    # returns a copy, not a mutated view
    assert "composite_loss" not in df.columns


def test_add_composite_loss_empty_dataframe() -> None:
    df = pd.DataFrame(
        columns=[
            "occupancy_rmse",
            "richness_recall",
            "vertical_guild_bias",
            "habitat_effect_bias",
            "false_absence_rate",
        ]
    )
    result = add_composite_loss(df)
    assert "composite_loss" in result.columns
    assert len(result) == 0


# ---------------------------------------------------------------------------
# is_dominated / pareto_front
# ---------------------------------------------------------------------------


def test_is_dominated_strictly_better_point_dominates() -> None:
    point = {"a": 5.0, "b": 5.0}
    others = pd.DataFrame([{"a": 3.0, "b": 3.0}])
    assert is_dominated(point, others, objectives=["a", "b"], minimize={"a": True, "b": True})


def test_is_dominated_equal_points_do_not_dominate() -> None:
    point = {"a": 3.0, "b": 3.0}
    others = pd.DataFrame([{"a": 3.0, "b": 3.0}])
    assert not is_dominated(point, others, objectives=["a", "b"], minimize=[True, True])


def test_is_dominated_mixed_minimize_sense() -> None:
    # a: minimize, b: maximize.
    point = {"a": 5.0, "b": 5.0}
    dominator = pd.DataFrame([{"a": 3.0, "b": 8.0}])
    assert is_dominated(point, dominator, objectives=["a", "b"], minimize={"a": True, "b": False})
    non_dominator = pd.DataFrame([{"a": 3.0, "b": 2.0}])  # worse on b (maximize)
    assert not is_dominated(
        point, non_dominator, objectives=["a", "b"], minimize={"a": True, "b": False}
    )


def test_pareto_front_known_set() -> None:
    # Two objectives, both minimize. Known non-dominated set: (1,4), (2,2), (4,1).
    # Dominated: (3,3) dominated by (2,2); (5,5) dominated by everything.
    df = pd.DataFrame(
        [
            {"id": "A", "x": 1.0, "y": 4.0},
            {"id": "B", "x": 2.0, "y": 2.0},
            {"id": "C", "x": 4.0, "y": 1.0},
            {"id": "D", "x": 3.0, "y": 3.0},
            {"id": "E", "x": 5.0, "y": 5.0},
        ]
    )
    front = pareto_front(df, objectives=["x", "y"], minimize={"x": True, "y": True})
    assert set(front["id"]) == {"A", "B", "C"}


def test_pareto_front_order_invariant() -> None:
    df = pd.DataFrame(
        [
            {"id": "A", "x": 1.0, "y": 4.0},
            {"id": "B", "x": 2.0, "y": 2.0},
            {"id": "C", "x": 4.0, "y": 1.0},
            {"id": "D", "x": 3.0, "y": 3.0},
            {"id": "E", "x": 5.0, "y": 5.0},
        ]
    )
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    front1 = pareto_front(df, objectives=["x", "y"], minimize=[True, True])
    front2 = pareto_front(shuffled, objectives=["x", "y"], minimize=[True, True])
    assert set(front1["id"]) == set(front2["id"])
    # Deterministic row order too.
    pd.testing.assert_frame_equal(front1.reset_index(drop=True), front2.reset_index(drop=True))


def test_pareto_front_empty_input() -> None:
    df = pd.DataFrame(columns=["x", "y"])
    front = pareto_front(df, objectives=["x", "y"], minimize=[True, True])
    assert len(front) == 0


# ---------------------------------------------------------------------------
# ranking_uncertainty
# ---------------------------------------------------------------------------


def _make_replication_df(
    group_value: str,
    platform_values: dict[str, list[float]],
) -> pd.DataFrame:
    rows = []
    for platform, values in platform_values.items():
        for i, v in enumerate(values):
            rows.append(
                {
                    "factor_group": group_value,
                    "platform": platform,
                    "replication_id": i,
                    "composite_loss": v,
                }
            )
    return pd.DataFrame(rows)


def test_ranking_uncertainty_clear_winner() -> None:
    rng = np.random.default_rng(1)
    df = _make_replication_df(
        "g1",
        {
            "static": list(rng.normal(0.1, 0.01, size=30)),
            "uav": list(rng.normal(0.9, 0.01, size=30)),
            "ugv": list(rng.normal(0.8, 0.01, size=30)),
        },
    )
    result = ranking_uncertainty(
        df, group_cols=["factor_group"], metric="composite_loss", minimize=True, seed=0
    )
    static_row = result.loc[result["platform"] == "static"].iloc[0]
    assert static_row["prob_best"] > 0.95
    # probabilities sum to ~1 within the group
    total = result.loc[result["factor_group"] == "g1", "prob_best"].sum()
    assert np.isclose(total, 1.0)


def test_ranking_uncertainty_near_tie_intermediate_probs() -> None:
    rng = np.random.default_rng(2)
    df = _make_replication_df(
        "g1",
        {
            "static": list(rng.normal(0.5, 0.2, size=50)),
            "uav": list(rng.normal(0.5, 0.2, size=50)),
        },
    )
    result = ranking_uncertainty(
        df, group_cols=["factor_group"], metric="composite_loss", minimize=True, seed=0
    )
    probs = result["prob_best"].to_numpy()
    assert np.all(probs > 0.05)
    assert np.all(probs < 0.95)
    assert np.isclose(probs.sum(), 1.0)


def test_ranking_uncertainty_deterministic_with_same_seed() -> None:
    rng = np.random.default_rng(3)
    df = _make_replication_df(
        "g1",
        {
            "static": list(rng.normal(0.3, 0.1, size=20)),
            "uav": list(rng.normal(0.6, 0.1, size=20)),
        },
    )
    result1 = ranking_uncertainty(df, group_cols=["factor_group"], seed=7, n_bootstrap=200)
    result2 = ranking_uncertainty(df, group_cols=["factor_group"], seed=7, n_bootstrap=200)
    pd.testing.assert_frame_equal(result1, result2)


def test_ranking_uncertainty_prob_best_in_unit_interval() -> None:
    rng = np.random.default_rng(4)
    df = _make_replication_df(
        "g1",
        {
            "static": list(rng.normal(0.3, 0.1, size=15)),
            "uav": list(rng.normal(0.6, 0.1, size=15)),
            "ugv": list(rng.normal(0.45, 0.1, size=15)),
        },
    )
    result = ranking_uncertainty(df, group_cols=["factor_group"], seed=5, n_bootstrap=300)
    assert result["prob_best"].between(0.0, 1.0).all()


def test_ranking_uncertainty_multiple_groups() -> None:
    rng = np.random.default_rng(5)
    df1 = _make_replication_df(
        "g1", {"static": list(rng.normal(0.1, 0.01, 20)), "uav": list(rng.normal(0.9, 0.01, 20))}
    )
    df2 = _make_replication_df(
        "g2", {"static": list(rng.normal(0.9, 0.01, 20)), "uav": list(rng.normal(0.1, 0.01, 20))}
    )
    df = pd.concat([df1, df2], ignore_index=True)
    result = ranking_uncertainty(df, group_cols=["factor_group"], seed=0)
    g1_static = result.loc[
        (result["factor_group"] == "g1") & (result["platform"] == "static"), "prob_best"
    ].iloc[0]
    g2_static = result.loc[
        (result["factor_group"] == "g2") & (result["platform"] == "static"), "prob_best"
    ].iloc[0]
    assert g1_static > 0.9
    assert g2_static < 0.1


def test_ranking_uncertainty_empty_input() -> None:
    df = pd.DataFrame(columns=["factor_group", "platform", "composite_loss"])
    result = ranking_uncertainty(df, group_cols=["factor_group"])
    assert len(result) == 0
    assert list(result.columns) == ["factor_group", "platform", "prob_best", "mean_metric"]

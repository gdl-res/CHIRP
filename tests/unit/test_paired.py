"""Paired comparison, probability-best and interaction estimates (WP6).

Built on synthetic frames with known answers: an analysis routine that cannot
recover an effect it was handed by construction cannot be trusted to find one in
the simulator's output.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forest_acoustics.experiments.paired import (
    HEADLINE_EXCLUDED_METRICS,
    is_headline_metric,
    paired_comparison,
    paired_differences,
    probability_best,
    two_way_interaction,
)


def make_frame(
    values: dict[str, list[float]], metric: str = "richness_recall"
) -> pd.DataFrame:
    """One row per (platform, block) with a known metric value."""
    rows = []
    for platform, series in values.items():
        for block, value in enumerate(series):
            rows.append(
                {
                    "truth_id": f"t{block}",
                    "replication_id": block,
                    "platform": platform,
                    metric: value,
                }
            )
    return pd.DataFrame(rows)


def test_paired_differences_match_blocks_not_row_order() -> None:
    frame = make_frame({"static": [0.5, 0.6, 0.7], "uav": [0.4, 0.4, 0.4]})
    shuffled = frame.sample(frac=1.0, random_state=0)
    differences = paired_differences(shuffled, "richness_recall", "static", "uav")
    assert sorted(differences.to_numpy()) == pytest.approx([0.1, 0.2, 0.3])


def test_paired_differences_drop_unmatched_blocks() -> None:
    """A block only one platform ran is not a difference."""
    frame = make_frame({"static": [0.5, 0.6, 0.7], "uav": [0.4, 0.4]})
    differences = paired_differences(frame, "richness_recall", "static", "uav")
    assert len(differences) == 2


def test_paired_differences_drop_non_finite_values() -> None:
    frame = make_frame({"static": [0.5, np.nan, 0.7], "uav": [0.4, 0.4, 0.4]})
    differences = paired_differences(frame, "richness_recall", "static", "uav")
    assert len(differences) == 2
    assert np.isfinite(differences).all()


def test_paired_comparison_recovers_a_known_mean_difference() -> None:
    frame = make_frame({"static": [0.5, 0.6, 0.7], "uav": [0.4, 0.4, 0.4]})
    result = paired_comparison(
        frame, "richness_recall", "static", "uav", higher_is_better=True
    )
    assert result.mean_difference == pytest.approx(0.2)
    assert result.n_pairs == 3
    assert result.probability_a_better == pytest.approx(1.0)


def test_orientation_flips_probability_for_a_loss_metric() -> None:
    """The same differences mean the opposite thing for an error metric."""
    frame = make_frame({"static": [0.5, 0.6, 0.7], "uav": [0.4, 0.4, 0.4]}, "occupancy_rmse")
    better_high = paired_comparison(
        frame, "occupancy_rmse", "static", "uav", higher_is_better=True
    )
    better_low = paired_comparison(
        frame, "occupancy_rmse", "static", "uav", higher_is_better=False
    )
    assert better_high.probability_a_better == pytest.approx(1.0)
    assert better_low.probability_a_better == pytest.approx(0.0)


def test_bootstrap_interval_brackets_the_mean() -> None:
    gen = np.random.default_rng(0)
    frame = make_frame(
        {"static": list(0.5 + gen.normal(0, 0.05, 200)), "uav": [0.4] * 200}
    )
    result = paired_comparison(
        frame, "richness_recall", "static", "uav", higher_is_better=True, seed=1
    )
    assert result.ci_low < result.mean_difference < result.ci_high


def test_bootstrap_interval_is_reproducible() -> None:
    frame = make_frame({"static": [0.5, 0.6, 0.7, 0.55], "uav": [0.4] * 4})
    kwargs = {"higher_is_better": True, "seed": 42}
    first = paired_comparison(frame, "richness_recall", "static", "uav", **kwargs)
    second = paired_comparison(frame, "richness_recall", "static", "uav", **kwargs)
    assert first.ci_low == second.ci_low
    assert first.ci_high == second.ci_high


def test_practical_equivalence_needs_an_explicit_threshold() -> None:
    """Zero threshold must never silently declare a tie."""
    frame = make_frame({"static": [0.5001], "uav": [0.5]})
    without = paired_comparison(
        frame, "richness_recall", "static", "uav", higher_is_better=True
    )
    assert not without.practically_equivalent

    with_threshold = paired_comparison(
        frame,
        "richness_recall",
        "static",
        "uav",
        higher_is_better=True,
        equivalence_threshold=0.01,
    )
    assert with_threshold.practically_equivalent


def test_a_real_difference_is_not_called_equivalent() -> None:
    frame = make_frame({"static": [0.9, 0.9], "uav": [0.4, 0.4]})
    result = paired_comparison(
        frame,
        "richness_recall",
        "static",
        "uav",
        higher_is_better=True,
        equivalence_threshold=0.01,
    )
    assert not result.practically_equivalent


def test_probability_best_sums_to_one() -> None:
    frame = make_frame(
        {"static": [0.9, 0.2, 0.5], "uav": [0.1, 0.8, 0.4], "ugv": [0.3, 0.3, 0.6]}
    )
    shares = probability_best(frame, "richness_recall", higher_is_better=True)
    assert shares.sum() == pytest.approx(1.0)
    assert shares.idxmax() in {"static", "uav", "ugv"}


def test_probability_best_splits_ties_evenly() -> None:
    """A tie is a tie, not a win for whichever platform sorts first."""
    frame = make_frame({"static": [0.5, 0.5], "uav": [0.5, 0.5]})
    shares = probability_best(frame, "richness_recall", higher_is_better=True)
    assert shares["static"] == pytest.approx(0.5)
    assert shares["uav"] == pytest.approx(0.5)


def test_probability_best_reports_no_dominant_platform() -> None:
    """Research question 8: a cell where nobody dominates must look like one."""
    frame = make_frame(
        {"static": [1.0, 0.0, 0.0], "uav": [0.0, 1.0, 0.0], "ugv": [0.0, 0.0, 1.0]}
    )
    shares = probability_best(frame, "richness_recall", higher_is_better=True)
    assert np.allclose(shares.to_numpy(), 1 / 3)


def test_interaction_is_zero_for_purely_additive_effects() -> None:
    """Two main effects and nothing else must leave no interaction residual."""
    rows = []
    for platform, p_effect in (("static", 0.0), ("uav", 0.2)):
        for terrain, t_effect in (("high", 0.0), ("low", 0.1)):
            rows.append(
                {
                    "factor_platform": platform,
                    "factor_traversability": terrain,
                    "richness_recall": 0.5 + p_effect + t_effect,
                }
            )
    result = two_way_interaction(
        pd.DataFrame(rows), "richness_recall", "factor_platform", "factor_traversability"
    )
    assert np.allclose(result["interaction"], 0.0, atol=1e-12)


def test_interaction_recovers_a_known_synthetic_effect() -> None:
    """A UAV that wins *only* on hard terrain is an interaction, not a main effect."""
    rows = [
        ("static", "high", 0.8),
        ("static", "low", 0.8),
        ("uav", "high", 0.4),
        ("uav", "low", 0.9),
    ]
    frame = pd.DataFrame(
        rows, columns=["factor_platform", "factor_traversability", "richness_recall"]
    )
    result = two_way_interaction(
        frame, "richness_recall", "factor_platform", "factor_traversability"
    )
    assert np.abs(result["interaction"]).max() > 0.1

    uav_low = result[
        (result["factor_platform"] == "uav") & (result["factor_traversability"] == "low")
    ]
    assert float(uav_low["interaction"].iloc[0]) > 0


def test_interaction_reports_cell_counts() -> None:
    frame = pd.DataFrame(
        {
            "factor_platform": ["static", "static", "uav"],
            "factor_traversability": ["high", "high", "low"],
            "richness_recall": [0.5, 0.7, 0.9],
        }
    )
    result = two_way_interaction(
        frame, "richness_recall", "factor_platform", "factor_traversability"
    )
    assert set(result["n"]) == {2, 1}


def test_localization_proxy_is_barred_from_headline_claims() -> None:
    """Corrective plan section 12.2, enforced rather than merely documented."""
    assert not is_headline_metric("localization_capability_proxy_m")
    assert not is_headline_metric("localization_error_m")
    assert is_headline_metric("richness_recall")
    assert is_headline_metric("occupancy_rmse")
    assert "localization_capability_proxy_m" in HEADLINE_EXCLUDED_METRICS


def test_pairing_requires_corrected_outputs() -> None:
    """Legacy tables have no pairing key, and must say so rather than guess."""
    frame = pd.DataFrame({"platform": ["static"], "richness_recall": [0.5]})
    with pytest.raises(ValueError, match="cannot pair rows"):
        paired_differences(frame, "richness_recall", "static", "uav")

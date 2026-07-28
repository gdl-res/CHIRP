"""Verification tests: Milestone-7 analysis limiting cases and invariants.

Maps to CLAUDE.md's Milestone-7 acceptance criteria -- "platform rankings can
be traced to explicit causal factors" (factorial ablation) and "uncertainty in
rankings is reported" (bootstrap ranking uncertainty) -- plus the math-model
§18 (Pareto / composite loss) and §20 (variance-based Sobol sensitivity)
invariants. These are directional / known-value checks on the analysis layer,
complementing the unit tests in ``tests/unit/test_{sensitivity,ablation,pareto}.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forest_acoustics.experiments.ablation import factorial_effects
from forest_acoustics.experiments.sensitivity import analyze_sobol
from forest_acoustics.metrics.pareto import (
    composite_ecological_loss,
    is_dominated,
    pareto_front,
    ranking_uncertainty,
)
from forest_acoustics.visualization import plot_pareto_front, plot_phase_diagram

# ---------------------------------------------------------------------------
# Sobol sensitivity recovers known variance structure (math §20).
# ---------------------------------------------------------------------------


def test_sobol_additive_function_first_order_approximates_total_order() -> None:
    # f = 3*x1 + 1*x2 over unit cubes: purely additive, so first-order ~ total
    # (no interaction variance) and x1 dominates x2.
    def f(x: np.ndarray) -> float:
        return 3.0 * x[0] + 1.0 * x[1]

    res = analyze_sobol(f, [(0.0, 1.0), (0.0, 1.0)], ["x1", "x2"], n_base=4096, seed=1)
    # First-order and total-order agree to within estimator noise (no interactions).
    assert np.allclose(res.first_order, res.total_order, atol=0.08)
    # x1 carries far more variance than x2 (coeff ratio 9:1).
    assert res.first_order[0] > res.first_order[1]
    assert res.total_order[0] > 0.5


def test_sobol_pure_interaction_shows_total_above_first_order() -> None:
    # f = x1*x2 on centered inputs: first-order indices are ~0 (no main effect
    # variance) while total-order indices are clearly positive (interaction).
    def f(x: np.ndarray) -> float:
        return x[0] * x[1]

    res = analyze_sobol(f, [(-1.0, 1.0), (-1.0, 1.0)], ["x1", "x2"], n_base=8192, seed=2)
    for i in range(2):
        assert res.total_order[i] > res.first_order[i]
        assert res.total_order[i] > 0.3


# ---------------------------------------------------------------------------
# Pareto front (math §18): non-dominated, order-invariant.
# ---------------------------------------------------------------------------


def _pareto_df() -> pd.DataFrame:
    # Two minimize objectives. Non-dominated set (lower-left frontier):
    # A(1,4), B(2,2), C(4,1). Dominated: D(3,3) (B dominates), E(5,5).
    return pd.DataFrame(
        {
            "name": ["A", "B", "C", "D", "E"],
            "obj1": [1.0, 2.0, 4.0, 3.0, 5.0],
            "obj2": [4.0, 2.0, 1.0, 3.0, 5.0],
        }
    )


def test_pareto_front_excludes_dominated_points() -> None:
    df = _pareto_df()
    front = pareto_front(df, ["obj1", "obj2"], minimize=[True, True])
    assert set(front["name"]) == {"A", "B", "C"}


def test_pareto_front_is_order_invariant() -> None:
    df = _pareto_df()
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    front_a = set(pareto_front(df, ["obj1", "obj2"], minimize=[True, True])["name"])
    front_b = set(pareto_front(shuffled, ["obj1", "obj2"], minimize=[True, True])["name"])
    assert front_a == front_b


def test_pareto_front_members_are_mutually_nondominated() -> None:
    df = _pareto_df()
    front = pareto_front(df, ["obj1", "obj2"], minimize=[True, True])
    others = front
    for _, row in front.iterrows():
        assert not is_dominated(row, others, ["obj1", "obj2"], minimize=[True, True])


# ---------------------------------------------------------------------------
# Composite ecological loss (math §18 eq147): monotone in each error term.
# ---------------------------------------------------------------------------


def _base_metrics() -> dict[str, float]:
    return {
        "occupancy_rmse": 0.2,
        "richness_recall": 0.8,
        "vertical_guild_bias": 0.1,
        "habitat_effect_bias": 0.1,
        "false_absence_rate": 0.1,
    }


@pytest.mark.parametrize(
    "field,delta,worse_direction",
    [
        ("occupancy_rmse", 0.3, +1),
        ("false_absence_rate", 0.3, +1),
        ("vertical_guild_bias", 0.3, +1),  # abs value grows
        ("habitat_effect_bias", 0.3, +1),
        ("richness_recall", -0.3, -1),  # lower recall = worse
    ],
)
def test_composite_loss_monotone_in_each_error_term(
    field: str, delta: float, worse_direction: int
) -> None:
    base = _base_metrics()
    worse = dict(base)
    worse[field] = base[field] + delta
    assert composite_ecological_loss(worse) > composite_ecological_loss(base)


def test_composite_loss_zero_when_no_error() -> None:
    perfect = {
        "occupancy_rmse": 0.0,
        "richness_recall": 1.0,
        "vertical_guild_bias": 0.0,
        "habitat_effect_bias": 0.0,
        "false_absence_rate": 0.0,
    }
    assert composite_ecological_loss(perfect) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Ablation factorial recovers injected causal effects ("traceable to factors").
# ---------------------------------------------------------------------------


def _factorial_df(a: float, b: float, c: float) -> pd.DataFrame:
    # metric = base + a*A + b*B + c*A*B, with A,B coded off=-1 / on=+1.
    rows = []
    for da in ("off", "on"):
        for ma in ("off", "on"):
            code_a = +1 if da == "on" else -1
            code_b = +1 if ma == "on" else -1
            metric = 10.0 + a * code_a + b * code_b + c * code_a * code_b
            rows.append(
                {
                    "platform": "ugv",
                    "factor_disturbance": da,
                    "factor_masking": ma,
                    "occupancy_rmse_mean": metric,
                }
            )
    return pd.DataFrame(rows)


def test_factorial_effects_recover_injected_effects() -> None:
    # Balanced +/-1 design: main effect = mean(+1) - mean(-1) = 2 * coefficient.
    df = _factorial_df(a=2.0, b=3.0, c=0.5)
    eff = factorial_effects(df, ["disturbance", "masking"], "occupancy_rmse_mean")
    by_term = dict(zip(eff["term"], eff["effect"], strict=True))
    assert by_term["disturbance"] == pytest.approx(4.0)  # 2*a
    assert by_term["masking"] == pytest.approx(6.0)  # 2*b
    assert by_term["disturbance:masking"] == pytest.approx(1.0)  # 2*c


def test_factorial_effect_is_zero_for_a_noncausal_factor() -> None:
    # masking has zero injected effect -> recovered ~0; disturbance is nonzero.
    df = _factorial_df(a=2.0, b=0.0, c=0.0)
    eff = factorial_effects(df, ["disturbance", "masking"], "occupancy_rmse_mean")
    by_term = dict(zip(eff["term"], eff["effect"], strict=True))
    assert by_term["masking"] == pytest.approx(0.0, abs=1e-9)
    assert abs(by_term["disturbance"]) > 1.0


# ---------------------------------------------------------------------------
# Ranking uncertainty is reported (M7 acceptance): probabilities, not hard 0/1.
# ---------------------------------------------------------------------------


def _replication_df(uav_vals: list[float], ugv_vals: list[float]) -> pd.DataFrame:
    rows = []
    for v in uav_vals:
        rows.append({"factor_x": "a", "platform": "uav", "composite_loss": v})
    for v in ugv_vals:
        rows.append({"factor_x": "a", "platform": "ugv", "composite_loss": v})
    return pd.DataFrame(rows)


def test_ranking_uncertainty_clear_winner_near_one() -> None:
    df = _replication_df([1.0, 1.1, 0.9], [5.0, 5.2, 4.8])  # uav clearly lower loss
    ru = ranking_uncertainty(
        df, group_cols=["factor_x"], metric="composite_loss", minimize=True, seed=0
    )
    probs = dict(zip(ru["platform"], ru["prob_best"], strict=True))
    assert probs["uav"] > 0.95
    assert probs["uav"] + probs["ugv"] == pytest.approx(1.0, abs=1e-9)


def test_ranking_uncertainty_near_tie_splits_probability() -> None:
    df = _replication_df([1.0, 1.2, 0.8], [1.1, 0.9, 1.3])  # overlapping
    ru = ranking_uncertainty(
        df, group_cols=["factor_x"], metric="composite_loss", minimize=True, seed=0
    )
    probs = dict(zip(ru["platform"], ru["prob_best"], strict=True))
    # Uncertainty is visible: neither platform is a certain winner.
    assert 0.0 < probs["uav"] < 1.0
    assert 0.0 < probs["ugv"] < 1.0
    for p in probs.values():
        assert 0.0 <= p <= 1.0


# ---------------------------------------------------------------------------
# Visualization smoke (phase diagram + Pareto front render non-empty PNGs).
# ---------------------------------------------------------------------------


def test_plot_phase_diagram_writes_png(tmp_path: Path) -> None:
    comparison = pd.DataFrame(
        {
            "factor_traversability": ["high", "high", "low", "low"],
            "factor_budget": ["equal_time", "equal_cost", "equal_time", "equal_cost"],
            "best_platform": ["static", "static", "ugv", "uav"],
        }
    )
    out = tmp_path / "phase.png"
    result = plot_phase_diagram(comparison, "traversability", "budget", out_path=out)
    assert Path(result).exists()
    assert Path(result).stat().st_size > 0


def test_plot_pareto_front_writes_png_and_requires_two_objectives(tmp_path: Path) -> None:
    df = _pareto_df()
    out = tmp_path / "pareto.png"
    result = plot_pareto_front(df, ["obj1", "obj2"], minimize=[True, True], out_path=out)
    assert Path(result).exists() and Path(result).stat().st_size > 0
    with pytest.raises(ValueError):
        plot_pareto_front(df, ["obj1"], minimize=[True], out_path=tmp_path / "bad.png")

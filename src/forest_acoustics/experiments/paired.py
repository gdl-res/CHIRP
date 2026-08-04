"""Paired cross-platform comparison, and direct two-way interaction estimates.

Why paired
----------
Under the corrected model every platform in a comparison group observes *one*
shared latent truth per replication (``truth_id``). Replication ``r`` is then a
matched block: the same animals, in the same places, calling at the same times,
sampled three different ways. The difference

.. math::

    \\Delta^{(r)}_{p_1,p_2} = M^{(r)}_{p_1} - M^{(r)}_{p_2}

therefore has the between-replication ecological variance differenced *out*,
which is usually far larger than the between-platform effect. Comparing
independent per-platform means -- all the legacy model could support, since its
platforms saw different animals -- throws that precision away and can hide a
real ordering under Monte Carlo noise.

Why not a single winner column
------------------------------
"Best platform" by mean alone reports a ranking without saying whether it is
distinguishable from a tie. The summaries here carry a bootstrap interval, a
probability-best, and an explicit practical-equivalence verdict, so a cell where
two platforms are indistinguishable is reported as such rather than being
awarded to whichever won by 0.3%.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "HEADLINE_EXCLUDED_METRICS",
    "PairedComparison",
    "is_headline_metric",
    "paired_comparison",
    "paired_differences",
    "probability_best",
    "two_way_interaction",
]

#: Metrics barred from headline platform-selection claims and best-platform
#: counts. ``localization_capability_proxy_m`` divides source distance by the
#: microphone count, so the array advantage is an assumption of the definition
#: rather than a finding (corrective plan section 12.2); ranking platforms on it
#: would restate the premise. ``localization_error_m`` is its legacy name.
HEADLINE_EXCLUDED_METRICS: frozenset[str] = frozenset(
    {"localization_capability_proxy_m", "localization_error_m"}
)


def is_headline_metric(metric: str) -> bool:
    """Whether ``metric`` may carry a headline platform-selection claim."""
    return metric not in HEADLINE_EXCLUDED_METRICS


@dataclass(frozen=True)
class PairedComparison:
    """One platform-vs-platform contrast on one metric."""

    metric: str
    platform_a: str
    platform_b: str
    n_pairs: int
    mean_difference: float
    ci_low: float
    ci_high: float
    probability_a_better: float
    practically_equivalent: bool
    equivalence_threshold: float

    def as_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "platform_a": self.platform_a,
            "platform_b": self.platform_b,
            "n_pairs": self.n_pairs,
            "mean_difference": self.mean_difference,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "probability_a_better": self.probability_a_better,
            "practically_equivalent": self.practically_equivalent,
            "equivalence_threshold": self.equivalence_threshold,
        }


#: Columns identifying one matched block. ``truth_id`` is the authoritative key
#: -- two rows share it exactly when they observed the same realization -- with
#: the scenario/replication pair as the fallback for outputs predating it.
_PAIR_KEYS: tuple[str, ...] = ("truth_id",)
_FALLBACK_PAIR_KEYS: tuple[str, ...] = ("comparison_group_id", "replication_id")


def _pair_keys(frame: pd.DataFrame) -> list[str]:
    if all(key in frame.columns for key in _PAIR_KEYS):
        return list(_PAIR_KEYS)
    keys = [key for key in _FALLBACK_PAIR_KEYS if key in frame.columns]
    if not keys:
        raise ValueError(
            "cannot pair rows: none of truth_id, comparison_group_id or "
            "replication_id is present. Paired analysis requires the corrected "
            "(v2) outputs."
        )
    return keys


def paired_differences(
    frame: pd.DataFrame,
    metric: str,
    platform_a: str,
    platform_b: str,
    *,
    platform_column: str = "platform",
) -> pd.Series:
    """Per-block ``metric`` differences, ``platform_a - platform_b``.

    Blocks in which either platform is missing, or in which the metric is not
    finite, are dropped -- an unmatched row is not a difference, and silently
    treating it as one would let a platform that failed in half the cells look
    better than one that ran everywhere.
    """
    keys = _pair_keys(frame)
    needed = [*keys, platform_column, metric]
    missing = [column for column in needed if column not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing required columns: {missing}")

    subset = frame.loc[frame[platform_column].isin([platform_a, platform_b]), needed]
    wide = subset.pivot_table(
        index=keys, columns=platform_column, values=metric, aggfunc="mean"
    )
    if platform_a not in wide.columns or platform_b not in wide.columns:
        return pd.Series(dtype=float)

    difference = wide[platform_a] - wide[platform_b]
    return difference[np.isfinite(difference)]


def _bootstrap_ci(
    values: np.ndarray,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])

    gen = np.random.default_rng(seed)
    draws = gen.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    low = float(np.quantile(draws, alpha / 2.0))
    high = float(np.quantile(draws, 1.0 - alpha / 2.0))
    return low, high


def paired_comparison(
    frame: pd.DataFrame,
    metric: str,
    platform_a: str,
    platform_b: str,
    *,
    higher_is_better: bool,
    equivalence_threshold: float = 0.0,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    platform_column: str = "platform",
) -> PairedComparison:
    """Summarize the ``platform_a`` vs ``platform_b`` contrast on ``metric``.

    Args:
        higher_is_better: orientation of the metric, so that
            ``probability_a_better`` means the same thing for recall (higher
            wins) and RMSE (lower wins).
        equivalence_threshold: differences no larger than this in magnitude are
            reported as practically equivalent. Zero disables the verdict, which
            is the honest default -- what counts as a meaningful difference is a
            per-metric scientific judgement, not something to invent here.
        seed: bootstrap resampling seed, so summaries are reproducible.
    """
    differences = paired_differences(
        frame, metric, platform_a, platform_b, platform_column=platform_column
    )
    values = np.asarray(differences, dtype=float)

    mean_difference = float(values.mean()) if values.size else float("nan")
    ci_low, ci_high = _bootstrap_ci(values, n_boot=n_boot, alpha=alpha, seed=seed)

    if values.size:
        wins = values > 0 if higher_is_better else values < 0
        probability = float(np.count_nonzero(wins) / values.size)
    else:
        probability = float("nan")

    equivalent = bool(
        equivalence_threshold > 0.0
        and values.size
        and abs(mean_difference) <= equivalence_threshold
    )

    return PairedComparison(
        metric=metric,
        platform_a=platform_a,
        platform_b=platform_b,
        n_pairs=int(values.size),
        mean_difference=mean_difference,
        ci_low=ci_low,
        ci_high=ci_high,
        probability_a_better=probability,
        practically_equivalent=equivalent,
        equivalence_threshold=equivalence_threshold,
    )


def probability_best(
    frame: pd.DataFrame,
    metric: str,
    *,
    higher_is_better: bool,
    platform_column: str = "platform",
) -> pd.Series:
    """Fraction of matched blocks in which each platform is the best.

    A distribution over platforms rather than a single winner: when it is
    roughly uniform the cell has no dominant platform, which is a result the
    study is specifically looking for (research question 8) and which a
    best-platform column cannot express.
    """
    keys = _pair_keys(frame)
    subset = frame[[*keys, platform_column, metric]].copy()
    subset = subset[np.isfinite(subset[metric])]
    if subset.empty:
        return pd.Series(dtype=float)

    ranked = subset.groupby(keys)[metric]
    target = ranked.transform("max" if higher_is_better else "min")
    winners = subset[subset[metric] == target]

    # A tie splits its block evenly rather than being awarded to whichever
    # platform happens to sort first.
    weight = 1.0 / winners.groupby(keys)[metric].transform("size")
    tally = winners.assign(_weight=weight).groupby(platform_column)["_weight"].sum()
    return (tally / subset.groupby(keys).ngroups).sort_values(ascending=False)


def two_way_interaction(
    frame: pd.DataFrame,
    metric: str,
    factor_a: str,
    factor_b: str,
) -> pd.DataFrame:
    """Cell means plus the interaction residual for two factors.

    First-order eta-squared values -- what the legacy program reported -- are
    main effects and cannot demonstrate an interaction (corrective plan section
    4.11). This computes the interaction term directly:

    .. math::

        I_{ij} = \\bar y_{ij} - \\bar y_{i\\cdot} - \\bar y_{\\cdot j} + \\bar y

    which is exactly the part of a cell mean the two main effects do not
    explain. Non-zero entries are where the effect of one factor *depends* on
    the level of the other -- the claim "UAVs win specifically when
    traversability is low" needs this, not two separate main effects.

    Returns one row per ``(factor_a, factor_b)`` cell with the cell mean, the
    two marginal means, the grand mean, the interaction term, and the cell
    count.
    """
    for column in (metric, factor_a, factor_b):
        if column not in frame.columns:
            raise KeyError(f"frame is missing required column {column!r}")

    subset = frame[[factor_a, factor_b, metric]].copy()
    subset = subset[np.isfinite(subset[metric])]
    if subset.empty:
        return pd.DataFrame(
            columns=[
                factor_a,
                factor_b,
                "cell_mean",
                "marginal_a",
                "marginal_b",
                "grand_mean",
                "interaction",
                "n",
            ]
        )

    grand = float(subset[metric].mean())
    cell = subset.groupby([factor_a, factor_b])[metric].agg(["mean", "size"])
    marginal_a = subset.groupby(factor_a)[metric].mean()
    marginal_b = subset.groupby(factor_b)[metric].mean()

    rows = []
    for (level_a, level_b), (cell_mean, count) in cell.iterrows():
        rows.append(
            {
                factor_a: level_a,
                factor_b: level_b,
                "cell_mean": float(cell_mean),
                "marginal_a": float(marginal_a[level_a]),
                "marginal_b": float(marginal_b[level_b]),
                "grand_mean": grand,
                "interaction": float(
                    cell_mean - marginal_a[level_a] - marginal_b[level_b] + grand
                ),
                "n": int(count),
            }
        )

    result = pd.DataFrame(rows)
    return result.sort_values(by=[factor_a, factor_b], kind="stable").reset_index(drop=True)

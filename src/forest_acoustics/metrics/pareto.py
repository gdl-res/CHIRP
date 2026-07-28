"""Composite ecological loss, Pareto-front analysis, and ranking uncertainty.

Implements math-model PDF Sec. 18 (composite ecological loss + Pareto
dominance, eq. 147-style weighted error sum) and the ranking-uncertainty
side of Sec. 20 (probability that each platform is the best performer,
under Monte-Carlo replication noise).

All functions here are pure and operate on plain :mod:`pandas` structures
(rows, Series, DataFrames) produced by
:mod:`forest_acoustics.experiments.aggregation` -- either the long
per-replication table (``replication_metrics.parquet`` /
:func:`forest_acoustics.experiments.aggregation.collect_replication_metrics`)
or the per-scenario-cell aggregated table (``aggregated_metrics.parquet`` /
:func:`forest_acoustics.experiments.aggregation.aggregate_metrics`, whose
numeric metric columns are suffixed ``<metric>_mean`` / ``<metric>_se``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_LOSS_WEIGHTS",
    "add_composite_loss",
    "composite_ecological_loss",
    "is_dominated",
    "pareto_front",
    "ranking_uncertainty",
]

#: Weights for the composite ecological loss (math-model PDF Sec. 18,
#: eq. 147-style weighted sum of ecological ERROR terms). Each entry names
#: an error term (larger = worse) and its weight in the sum:
#:
#: - ``occupancy_rmse``: root-mean-square error between estimated and true
#:   occupancy probability (already an error; see
#:   :func:`forest_acoustics.metrics.ecological.occupancy_rmse`).
#: - ``richness_error``: ``1 - richness_recall``, i.e. the fraction of true
#:   species richness *missed* (recall is a "higher is better" metric;
#:   this is its complementary error).
#: - ``vertical_guild_bias_abs``: ``abs(vertical_guild_bias)``, the
#:   magnitude of over/under-representation of canopy-vs-ground guilds in
#:   detections relative to true occupancy (the signed bias itself is not
#:   monotonically "worse" in one direction, so the composite loss uses its
#:   absolute value).
#: - ``habitat_effect_bias_abs``: ``abs(habitat_effect_bias)``, the
#:   magnitude of signed bias in recovered habitat-effect coefficients.
#: - ``false_absence_rate``: fraction of truly-occupied (species, site)
#:   cells with zero detections (already an error).
#:
#: All weights default to ``1.0`` (an unweighted sum); callers performing
#: a weighted-utility sensitivity analysis (CLAUDE.md "Multi-objective
#: comparison") should override explicit weights and document the choice.
DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "occupancy_rmse": 1.0,
    "richness_error": 1.0,
    "vertical_guild_bias_abs": 1.0,
    "habitat_effect_bias_abs": 1.0,
    "false_absence_rate": 1.0,
}

# Maps each composite-loss error term to the underlying metric column(s) it
# is derived from, and how to derive it. ``None`` transform means "used
# as-is"; otherwise a callable of the raw column value.
_DIRECT_TERMS: dict[str, str] = {
    "occupancy_rmse": "occupancy_rmse",
    "false_absence_rate": "false_absence_rate",
}
_ABS_TERMS: dict[str, str] = {
    "vertical_guild_bias_abs": "vertical_guild_bias",
    "habitat_effect_bias_abs": "habitat_effect_bias",
}
_RECALL_COMPLEMENT_TERMS: dict[str, str] = {
    "richness_error": "richness_recall",
}


def _lookup(row: Mapping[str, object] | pd.Series, *names: str) -> float | None:
    """Return the first present, non-missing value among ``names`` in ``row``.

    Tries the ``_mean``-suffixed column name first (aggregated table),
    then the bare name (replication table), for each candidate in
    ``names``.
    """
    for name in names:
        for candidate in (f"{name}_mean", name):
            if candidate in row:
                value: Any = row[candidate]
                if value is None:
                    continue
                if isinstance(value, float) and np.isnan(value):
                    continue
                try:
                    if pd.isna(value):
                        continue
                except (TypeError, ValueError):
                    pass
                return float(value)
    return None


def composite_ecological_loss(
    row: Mapping[str, object] | pd.Series,
    weights: Mapping[str, float] | None = None,
) -> float:
    """Weighted sum of ecological error terms for a single row (eq. 147-style).

    ``row`` may be a :class:`pandas.Series` or a plain mapping/dict, and may
    come from either the aggregated table (``<metric>_mean`` columns) or
    the replication table (bare ``<metric>`` columns) -- both are detected
    automatically, preferring the ``_mean`` suffix when both are present.

    Term mapping (see :data:`DEFAULT_LOSS_WEIGHTS` for the full
    documentation of each term):

    - ``occupancy_rmse``: taken as-is from an ``occupancy_rmse`` column.
    - ``richness_error``: ``1 - richness_recall`` from a ``richness_recall``
      column.
    - ``vertical_guild_bias_abs``: ``abs(vertical_guild_bias)`` from a
      ``vertical_guild_bias`` column.
    - ``habitat_effect_bias_abs``: ``abs(habitat_effect_bias)`` from a
      ``habitat_effect_bias`` column.
    - ``false_absence_rate``: taken as-is from a ``false_absence_rate``
      column.

    A term whose underlying column is absent (or ``NaN``) from ``row`` is
    **skipped entirely** -- it contributes neither loss nor weight to the
    sum (i.e. the sum is only over the terms that are actually present).
    If no terms are present at all, returns ``0.0``.

    Larger return values indicate worse ecological performance.
    """
    resolved_weights = dict(DEFAULT_LOSS_WEIGHTS if weights is None else weights)

    total = 0.0
    for term, column in _DIRECT_TERMS.items():
        if term not in resolved_weights:
            continue
        value = _lookup(row, column)
        if value is None:
            continue
        total += resolved_weights[term] * value

    for term, column in _ABS_TERMS.items():
        if term not in resolved_weights:
            continue
        value = _lookup(row, column)
        if value is None:
            continue
        total += resolved_weights[term] * abs(value)

    for term, column in _RECALL_COMPLEMENT_TERMS.items():
        if term not in resolved_weights:
            continue
        value = _lookup(row, column)
        if value is None:
            continue
        total += resolved_weights[term] * (1.0 - value)

    return float(total)


def add_composite_loss(
    df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    out_col: str = "composite_loss",
) -> pd.DataFrame:
    """Vectorized :func:`composite_ecological_loss` over every row of ``df``.

    Returns a copy of ``df`` with an added ``out_col`` column. Works on
    either the aggregated (``<metric>_mean``) or replication (bare
    ``<metric>``) schema, matching :func:`composite_ecological_loss`
    row-for-row.
    """
    result = df.copy()
    if result.empty:
        result[out_col] = pd.Series(dtype=float)
        return result
    result[out_col] = result.apply(
        lambda row: composite_ecological_loss(row, weights=weights), axis=1
    )
    return result


def is_dominated(
    point: Mapping[str, object] | pd.Series,
    others: pd.DataFrame,
    objectives: Sequence[str],
    minimize: Mapping[str, bool] | Sequence[bool],
) -> bool:
    """Return whether ``point`` is Pareto-dominated by any row in ``others``.

    ``point`` is dominated if some row in ``others`` is no worse than
    ``point`` in every objective and strictly better in at least one
    objective, under the per-objective ``minimize`` sense (``True`` means
    lower values are better for that objective; ``False`` means higher is
    better).

    ``minimize`` may be a mapping keyed by objective name or a sequence
    aligned positionally with ``objectives``.

    A row in ``others`` that is identical to ``point`` in every objective
    does not dominate it (dominance requires strict improvement in at
    least one objective), matching the standard Pareto-dominance
    definition.
    """
    if isinstance(minimize, Mapping):
        minimize_flags = [bool(minimize[obj]) for obj in objectives]
    else:
        minimize_flags = [bool(m) for m in minimize]
        if len(minimize_flags) != len(objectives):
            raise ValueError(
                f"minimize sequence length {len(minimize_flags)} != "
                f"len(objectives) {len(objectives)}"
            )

    point_values = [float(cast(Any, point[obj])) for obj in objectives]

    for _, other in others.iterrows():
        other_values = [float(other[obj]) for obj in objectives]
        no_worse_all = True
        strictly_better_any = False
        for p_val, o_val, lower_is_better in zip(
            point_values, other_values, minimize_flags, strict=True
        ):
            if lower_is_better:
                no_worse = o_val <= p_val
                strictly_better = o_val < p_val
            else:
                no_worse = o_val >= p_val
                strictly_better = o_val > p_val
            if not no_worse:
                no_worse_all = False
                break
            if strictly_better:
                strictly_better_any = True
        if no_worse_all and strictly_better_any:
            return True
    return False


def pareto_front(
    df: pd.DataFrame,
    objectives: Sequence[str],
    minimize: Mapping[str, bool] | Sequence[bool],
) -> pd.DataFrame:
    """Return the non-dominated subset of ``df`` under ``objectives``.

    Uses :func:`is_dominated` pairwise (O(n^2), adequate for the modest
    scenario-cell counts produced by the experiment matrix). The result is
    order-invariant: the same set of rows is returned regardless of the
    input row order (it is de-duplicated by dropping the original index
    and re-sorting).

    Row order in the returned frame is deterministic: sorted by
    ``objectives`` (ascending), independent of input order.
    """
    if df.empty:
        return df.copy()

    reset = df.reset_index(drop=True)
    keep_mask = []
    for i in range(len(reset)):
        point = reset.iloc[i]
        others = reset.drop(index=i)
        keep_mask.append(not is_dominated(point, others, objectives, minimize))

    front = reset.loc[keep_mask].copy()
    front = front.sort_values(by=list(objectives), kind="stable").reset_index(drop=True)
    return front


def ranking_uncertainty(
    replication_df: pd.DataFrame,
    *,
    group_cols: Sequence[str],
    platform_col: str = "platform",
    metric: str = "composite_loss",
    minimize: bool = True,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap the probability that each platform is the best performer.

    For every combination of ``group_cols`` (typically the non-platform
    ``factor_<name>`` columns identifying a scenario cell), and for every
    platform present within that group, resamples (with replacement) that
    platform's per-replication ``metric`` values ``n_bootstrap`` times,
    computes the bootstrap-sample mean, and -- per bootstrap draw --
    determines which platform has the best (``min`` if ``minimize`` else
    ``max``) mean. ``prob_best`` for a platform is the fraction of the
    ``n_bootstrap`` draws it won.

    This quantifies uncertainty in platform ranking (CLAUDE.md Milestone-7
    acceptance criterion "uncertainty in rankings is reported" / math-model
    PDF Sec. 20): a clear winner has ``prob_best`` near ``1.0`` for one
    platform and near ``0.0`` for the rest; a near-tie spreads probability
    across platforms.

    Parameters
    ----------
    replication_df:
        Long per-replication metrics table (e.g.
        :func:`forest_acoustics.experiments.aggregation.collect_replication_metrics`
        output, optionally passed through :func:`add_composite_loss` first
        if ``metric="composite_loss"``).
    group_cols:
        Columns identifying a scenario cell / factor combination, excluding
        ``platform_col``. May be empty (a single global group).
    platform_col:
        Column identifying the platform.
    metric:
        Column to bootstrap and compare across platforms.
    minimize:
        ``True`` if lower ``metric`` values are better (e.g.
        ``composite_loss``); ``False`` if higher is better.
    n_bootstrap:
        Number of bootstrap resamples per group.
    seed:
        Seed for :func:`numpy.random.default_rng`; results are deterministic
        given the same ``seed`` and input data.

    Returns
    -------
    pandas.DataFrame
        Tidy rows: ``group_cols`` + ``platform_col`` + ``prob_best`` +
        ``mean_metric`` (the platform's plain across-replication mean, not
        a bootstrap statistic). ``prob_best`` lies in ``[0, 1]`` and sums to
        ~1.0 across platforms within a group (exactly 1.0 unless a
        bootstrap draw ties for best across platforms, in which case the
        tie is broken by taking the first platform in sorted order, so the
        sum remains exactly 1.0 regardless).
    """
    rng = np.random.default_rng(seed)
    group_cols = list(group_cols)

    if replication_df.empty:
        return pd.DataFrame(columns=[*group_cols, platform_col, "prob_best", "mean_metric"])

    if group_cols:
        grouped = replication_df.groupby(group_cols, dropna=False, sort=True)
        group_iter = list(grouped)
    else:
        group_iter = [((), replication_df)]

    records: list[dict[str, object]] = []
    for key, group in group_iter:
        key_values = key if isinstance(key, tuple) else (key,)
        platforms = sorted(group[platform_col].dropna().unique().tolist())
        if not platforms:
            continue

        values_by_platform: dict[str, np.ndarray] = {}
        mean_by_platform: dict[str, float] = {}
        for platform in platforms:
            values = (
                group.loc[group[platform_col] == platform, metric].dropna().to_numpy(dtype=float)
            )
            values_by_platform[platform] = values
            mean_by_platform[platform] = float(values.mean()) if len(values) else float("nan")

        wins = dict.fromkeys(platforms, 0)
        valid_platforms = [p for p in platforms if len(values_by_platform[p]) > 0]
        for _ in range(n_bootstrap):
            draw_means: dict[str, float] = {}
            for platform in valid_platforms:
                values = values_by_platform[platform]
                sample = rng.choice(values, size=len(values), replace=True)
                draw_means[platform] = float(sample.mean())
            if not draw_means:
                continue
            target = min(draw_means.values()) if minimize else max(draw_means.values())
            winner = sorted(p for p, v in draw_means.items() if v == target)[0]
            wins[winner] += 1

        for platform in platforms:
            row: dict[str, object] = dict(zip(group_cols, key_values, strict=True))
            row[platform_col] = platform
            row["prob_best"] = wins[platform] / n_bootstrap if n_bootstrap > 0 else float("nan")
            row["mean_metric"] = mean_by_platform[platform]
            records.append(row)

    ordered_columns = [*group_cols, platform_col, "prob_best", "mean_metric"]
    result = pd.DataFrame(records, columns=ordered_columns)
    if group_cols and not result.empty:
        result = result.sort_values(by=[*group_cols, platform_col], kind="stable").reset_index(
            drop=True
        )
    elif not result.empty:
        result = result.sort_values(by=[platform_col], kind="stable").reset_index(drop=True)
    return result

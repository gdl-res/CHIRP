"""Priority-5 structural-robustness analysis: does the platform ranking survive
structural/parameter perturbations?

Implements CLAUDE.md "Priority 5: structural robustness" / the primary
research question "under which parameter regimes is no single platform
dominant?" seen from a different angle: rather than asking WHICH platform
wins, this module asks whether the WINNING platform (by some primary
ecological metric) stays the same when a structural or parameter choice --
an alternative propagation parameterization, classifier error, an
alternative disturbance kernel, etc. -- is swapped for another plausible
one. A ranking that flips under a swap is fragile with respect to that
structural choice; a ranking that survives every level of the perturbation
is robust to it.

This module is a thin, read-only analysis layer over an already-aggregated
``aggregated_metrics.parquet`` table (see
:func:`forest_acoustics.experiments.aggregation.aggregate_metrics`), in the
same spirit as :mod:`forest_acoustics.experiments.ablation` (2-level
factorial effects) and :func:`forest_acoustics.metrics.pareto.ranking_uncertainty`
(bootstrap win probabilities): it does not run simulations or touch the
simulation engine, config, or metrics modules -- it only reads the fixed
on-disk contract those modules already produce and re-summarizes it.

See ``configs/experiments/priority5_robustness.yaml`` for a concrete
structural-robustness manifest (a 3-platform x 2-propagation x
2-classifier grid) that produces a table this module can consume directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from forest_acoustics.io.results import read_parquet

__all__ = ["ranking_stability", "robustness_summary", "stability_fraction"]


def _factor_column(perturbation_factor: str) -> str:
    return f"factor_{perturbation_factor}"


def ranking_stability(
    aggregated: pd.DataFrame,
    *,
    perturbation_factor: str,
    group_cols: Sequence[str] | None = None,
    primary_metric: str = "richness_recall_mean",
    higher_is_better: bool = True,
) -> pd.DataFrame:
    """Report whether the winning platform is stable across a perturbation.

    `aggregated` is an aggregated-metrics table (e.g. the return value of
    :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`, or
    the parquet file it writes): it must have a ``platform`` column, a
    ``factor_<perturbation_factor>`` column giving the level of the
    structural/parameter perturbation under study, and the `primary_metric`
    column (already ``_mean``-suffixed, e.g. ``"richness_recall_mean"`` --
    unlike :func:`forest_acoustics.experiments.aggregation.platform_comparison`,
    which takes a bare metric name and appends ``_mean`` itself, this
    function takes the aggregated column name directly).

    For every distinct combination of `group_cols` (by default: every other
    ``factor_<name>`` column present in `aggregated`, excluding
    ``factor_<perturbation_factor>`` itself and ``factor_platform`` -- the
    latter is excluded for the same reason
    :func:`~forest_acoustics.experiments.aggregation.platform_comparison`
    excludes it: when the manifest itself defines a ``platform`` factor to
    select which single platform is enabled per cell, ``factor_platform``
    duplicates the ``platform`` grouping column one-for-one, and grouping on
    it would put every platform in its own singleton group and defeat the
    cross-platform winner search entirely), and for EACH level of the
    perturbation factor observed within that group: determines the winning
    platform by `primary_metric` (``max`` if `higher_is_better` else
    ``min``, ties broken by choosing the alphabetically-first tied platform
    name -- identical tie-break rule to
    :func:`~forest_acoustics.experiments.aggregation.platform_comparison`).
    A group's ranking is ``stable`` if the same platform wins at every
    perturbation level observed for that group.

    Parameters
    ----------
    aggregated:
        Aggregated-metrics table, e.g.
        :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`
        output.
    perturbation_factor:
        Name of the structural/parameter factor being perturbed (without
        the ``factor_`` prefix), e.g. ``"propagation"`` or ``"classifier"``.
        `aggregated` must have a matching ``factor_<perturbation_factor>``
        column.
    group_cols:
        Columns identifying a scenario-cell group to hold fixed while
        varying the perturbation factor. If ``None`` (the default), every
        ``factor_<name>`` column in `aggregated` other than
        ``factor_<perturbation_factor>`` and ``factor_platform`` is used.
        May be empty (a single global group).
    primary_metric:
        Already-aggregated (``_mean``-suffixed) metric column used to pick
        the winning platform, e.g. ``"richness_recall_mean"``.
    higher_is_better:
        ``True`` (the default) picks the platform with the maximum
        `primary_metric` value as the winner at each perturbation level;
        ``False`` (e.g. for an error-like metric such as
        ``occupancy_rmse_mean``) picks the minimum.

    Returns
    -------
    pandas.DataFrame
        Tidy rows, one per distinct `group_cols` combination, with columns:

        - `group_cols` (as given, or the default set described above);
        - ``winner_<level>`` for every distinct level string observed in
          ``factor_<perturbation_factor>`` across the whole table (levels
          sorted lexicographically for deterministic column order/naming)
          -- the winning platform at that level for this group, or ``None``
          if this group has no rows at that level;
        - ``winners``: a sorted tuple of the distinct non-``None`` winners
          observed across all levels for this group (a set, made
          deterministic and hashable/parquet-friendly by sorting into a
          tuple);
        - ``stable``: ``bool``, ``True`` iff ``winners`` has at most one
          distinct entry (i.e. the same platform won at every perturbation
          level this group has data for; a group with only one observed
          level, or none, is vacuously/trivially stable);
        - ``n_levels``: ``int``, the number of perturbation levels this
          group actually has a winner for (i.e. ``len(winners)``'s
          denominator, not ``len(winners)`` itself -- a group can have
          ``n_levels == 2`` and still be stable if both levels agree on the
          winner).

        Row order is deterministic: sorted by `group_cols` (stable sort);
        with no `group_cols`, a single row.

    Raises
    ------
    KeyError
        If ``platform``, ``factor_<perturbation_factor>``, `primary_metric`,
        or any explicitly-given `group_cols` entry is not a column of
        `aggregated`.
    """
    perturbation_col = _factor_column(perturbation_factor)

    if "platform" not in aggregated.columns:
        raise KeyError("`aggregated` has no 'platform' column")
    if perturbation_col not in aggregated.columns:
        available = sorted(c for c in aggregated.columns if c.startswith("factor_"))
        raise KeyError(
            f"perturbation_factor {perturbation_factor!r} has no {perturbation_col!r} "
            f"column in `aggregated`; available factor columns: {available}"
        )
    if primary_metric not in aggregated.columns:
        available_metrics = sorted(c for c in aggregated.columns if c.endswith("_mean"))
        raise KeyError(
            f"primary_metric {primary_metric!r} is not a column of `aggregated`; "
            f"available mean-metric columns: {available_metrics}"
        )

    all_factor_cols = sorted(c for c in aggregated.columns if c.startswith("factor_"))
    if group_cols is None:
        resolved_group_cols = [
            c for c in all_factor_cols if c not in (perturbation_col, "factor_platform")
        ]
    else:
        resolved_group_cols = list(group_cols)
        for col in resolved_group_cols:
            if col not in aggregated.columns:
                raise KeyError(f"group_cols entry {col!r} is not a column of `aggregated`")

    levels = sorted(aggregated[perturbation_col].dropna().astype(str).unique().tolist())
    winner_columns = [f"winner_{level}" for level in levels]
    ordered_columns = [*resolved_group_cols, *winner_columns, "winners", "stable", "n_levels"]

    if aggregated.empty or not levels:
        return pd.DataFrame(columns=ordered_columns)

    if resolved_group_cols:
        grouped = aggregated.groupby(resolved_group_cols, dropna=False, sort=True)
        group_iter = list(grouped)
    else:
        group_iter = [((), aggregated)]

    records: list[dict[str, object]] = []
    for key, group in group_iter:
        key_values = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(resolved_group_cols, key_values, strict=True))

        winners_by_level: dict[str, str | None] = {}
        for level in levels:
            level_rows = group.loc[group[perturbation_col].astype(str) == level]
            if level_rows.empty:
                winners_by_level[level] = None
                continue

            values_by_platform: dict[str, float] = {}
            for platform, platform_rows in level_rows.groupby("platform", dropna=False):
                values = platform_rows[primary_metric].dropna()
                if values.empty:
                    continue
                values_by_platform[str(platform)] = float(values.mean())

            if not values_by_platform:
                winners_by_level[level] = None
                continue

            target = (
                max(values_by_platform.values())
                if higher_is_better
                else min(values_by_platform.values())
            )
            tied = sorted(p for p, v in values_by_platform.items() if v == target)
            winners_by_level[level] = tied[0]

        for level in levels:
            row[f"winner_{level}"] = winners_by_level[level]

        observed_winners = [w for w in winners_by_level.values() if w is not None]
        distinct_winners = tuple(sorted(set(observed_winners)))
        row["winners"] = distinct_winners
        row["n_levels"] = len(observed_winners)
        row["stable"] = len(distinct_winners) <= 1

        records.append(row)

    result = pd.DataFrame(records, columns=ordered_columns)
    if resolved_group_cols and not result.empty:
        result = result.sort_values(by=resolved_group_cols, kind="stable").reset_index(drop=True)
    return result


def stability_fraction(stability_df: pd.DataFrame) -> float:
    """Fraction of groups whose ranking is `stable`, in ``[0, 1]``.

    `stability_df` is the output of :func:`ranking_stability` (or
    :func:`robustness_summary`). This is the headline "how robust is the
    platform ranking" number: ``1.0`` means every group's winning platform
    was unchanged across every observed level of the perturbation;
    ``0.0`` means it flipped in every group.

    Returns ``float("nan")`` if `stability_df` has no rows (there is
    nothing to compute a fraction over).

    Raises:
        KeyError: if `stability_df` has no ``stable`` column (i.e. it is
            not the output of :func:`ranking_stability`).
    """
    if "stable" not in stability_df.columns:
        raise KeyError(
            "`stability_df` has no 'stable' column; pass the output of "
            "`ranking_stability` (or `robustness_summary`)"
        )
    if stability_df.empty:
        return float("nan")
    return float(stability_df["stable"].astype(bool).mean())


def robustness_summary(
    experiment_dir: str | Path,
    *,
    perturbation_factor: str,
    primary_metric: str = "richness_recall_mean",
    higher_is_better: bool = True,
    group_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """:func:`ranking_stability` over ``<experiment_dir>/aggregated_metrics.parquet``.

    Thin, disk-reading convenience wrapper: reads the aggregated-metrics
    table written by
    :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`
    (e.g. as part of a Priority-5 robustness manifest run, see
    `configs/experiments/priority5_robustness.yaml`) and hands it to
    :func:`ranking_stability` unchanged, along with `perturbation_factor`,
    `primary_metric`, `higher_is_better`, and `group_cols`.

    Raises:
        FileNotFoundError: if ``<experiment_dir>/aggregated_metrics.parquet``
            does not exist.
        KeyError: if ``platform``, ``factor_<perturbation_factor>``,
            `primary_metric`, or any explicit `group_cols` entry is absent
            from the aggregated table (see :func:`ranking_stability`).
    """
    experiment_dir = Path(experiment_dir)
    aggregated_path = experiment_dir / "aggregated_metrics.parquet"
    if not aggregated_path.is_file():
        raise FileNotFoundError(
            f"no aggregated_metrics.parquet under {experiment_dir}; run "
            f"forest_acoustics.experiments.aggregation.aggregate_metrics "
            f"(or aggregate_experiment) first"
        )
    aggregated = read_parquet(aggregated_path)
    return ranking_stability(
        aggregated,
        perturbation_factor=perturbation_factor,
        group_cols=group_cols,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
    )

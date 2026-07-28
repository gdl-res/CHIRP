"""Disturbance-STUDY analytics: recovery curves, settling reports, and bias.

Milestone-6 acceptance (CLAUDE.md "Milestone 6: disturbance study" and
"Priority 2: disturbance and recovery") requires "interpretable recovery
curves" as an experiment-runner output. This module provides:

- the *analytic* recovery curve (:func:`analytic_recovery_curve`), a tidy
  wrapper around :func:`forest_acoustics.disturbance.recovery_curve`
  evaluating the closed-form recovery multiplier ``R(W)`` at chosen settling
  times, for plotting the theoretical shape or overlaying it on simulated
  results;
- the *simulated* counterpart (:func:`recovery_curve_from_experiment`),
  which reads a Priority-2-style experiment's ``aggregated_metrics.parquet``
  (produced by :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`)
  and tabulates a chosen recorded-activity metric against the settling-time
  factor actually varied across scenario cells;
- :func:`min_settling_report`, the "minimum settling time to recover
  80%/95% of baseline activity" study output, wrapping
  :func:`forest_acoustics.disturbance.min_settling_time_s`;
- :func:`ignoring_disturbance_bias`, quantifying the error an analyst who
  ignores disturbance entirely would incur, by pivoting an aggregated-metrics
  table on a disturbance on/off factor.

All functions here are pure with respect to their inputs (no hidden global
state, no file writes) except that :func:`recovery_curve_from_experiment`
reads one parquet file from disk, matching the read-only pattern used
elsewhere in :mod:`forest_acoustics.experiments.aggregation`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from numpy.typing import ArrayLike

from forest_acoustics.disturbance import min_settling_time_s
from forest_acoustics.disturbance import recovery_curve as _recovery_curve
from forest_acoustics.io.results import read_parquet

__all__ = [
    "analytic_recovery_curve",
    "ignoring_disturbance_bias",
    "min_settling_report",
    "recovery_curve_from_experiment",
]


def analytic_recovery_curve(
    amplitude: float, recovery_time_s: float, settling_times_s: ArrayLike
) -> pd.DataFrame:
    """Tidy table of the analytic (closed-form) recovery curve ``R(W)``.

    Thin wrapper around :func:`forest_acoustics.disturbance.recovery_curve`
    (math-model doc §13, treating the settling time ``W`` as the elapsed
    time since exposure onset): evaluates the recovery multiplier at each
    settling time in ``settling_times_s`` and returns a tidy DataFrame
    suitable for plotting or reporting, rather than a bare array.

    Args:
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds
            (``tau``).
        settling_times_s: array-like of settling times (elapsed times since
            exposure onset), seconds, at which to evaluate the curve.
            Expected non-decreasing for the returned table to read as an
            ordered curve, but any array is accepted (the table is not
            re-sorted -- row order mirrors input order).

    Returns:
        DataFrame with columns ``settling_time_s`` (the input values, as
        given) and ``recovered_fraction`` (``R(W)`` at each, in
        ``[1 - amplitude, 1]``, non-decreasing when the input settling times
        are non-decreasing -- see
        :func:`forest_acoustics.disturbance.recovery_curve`).
    """
    recovered = _recovery_curve(amplitude, recovery_time_s, settling_times_s)
    return pd.DataFrame(
        {
            "settling_time_s": pd.Series(settling_times_s, dtype=float).to_numpy(),
            "recovered_fraction": recovered,
        }
    )


def recovery_curve_from_experiment(
    output_dir: str | Path,
    *,
    settling_factor: str = "factor_settling",
    metric: str = "effective_recording_fraction_mean",
) -> pd.DataFrame:
    """Tidy table of the SIMULATED recovery curve(s) from an experiment batch.

    The measured counterpart to :func:`analytic_recovery_curve`: instead of
    evaluating the closed-form ``R(W)`` directly, this reads
    ``<output_dir>/aggregated_metrics.parquet`` (as written by
    :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`) from
    a settling-time scenario matrix (e.g.
    ``configs/experiments/priority2_disturbance.yaml``) and tabulates the
    chosen recorded-activity ``metric`` against the ``settling_factor``
    column that was actually varied across scenario cells.

    Grouping: rows are grouped by ``settling_factor`` together with every
    other ``factor_*`` column present in the aggregated table (e.g.
    ``factor_amplitude``, ``factor_recovery``) -- so, when those other
    factors also vary, this returns *multiple* recovery curves (one per
    combination of the other factor levels), all in one long/tidy table
    rather than one curve per call. Within each such group, ``metric`` is
    averaged across scenario cells sharing that combination of factor
    levels (ordinarily a single scenario cell per combination, in which
    case this is a no-op mean; grouping is still applied for robustness and
    to keep the function's semantics well-defined even if the same factor
    combination is repeated in a manifest).

    Args:
        output_dir: an experiment batch output directory containing
            ``aggregated_metrics.parquet``.
        settling_factor: name of the ``factor_*`` column identifying the
            varied settling level, e.g. ``"factor_settling"`` (matching
            ``configs/experiments/priority2_disturbance.yaml``'s
            ``settling`` factor).
        metric: name of the (already-aggregated, ``_mean``-suffixed by
            convention) metric column to tabulate, e.g.
            ``"effective_recording_fraction_mean"``.

    Returns:
        DataFrame with columns ``[settling_factor, *other_factor_columns,
        metric]``, sorted by ``[*other_factor_columns, settling_factor]``
        (lexicographic order on the raw factor-level labels -- e.g.
        ``"long"`` < ``"medium"`` < ``"short"`` -- not a numeric settling-time
        order, since this function only sees the level *names* used in the
        manifest, not the numeric ``settling_time_s`` each name maps to;
        callers wanting a specific temporal order should reorder the result,
        e.g. via ``pd.Categorical`` with an explicit level ordering).

    Raises:
        KeyError: if ``settling_factor`` or ``metric`` is not a column of
            ``aggregated_metrics.parquet``, naming the missing column and
            listing the columns that ARE available.
    """
    output_dir = Path(output_dir)
    aggregated = read_parquet(output_dir / "aggregated_metrics.parquet")

    if settling_factor not in aggregated.columns:
        raise KeyError(
            f"settling_factor {settling_factor!r} is not a column of "
            f"{output_dir / 'aggregated_metrics.parquet'}; available columns: "
            f"{sorted(aggregated.columns)}"
        )
    if metric not in aggregated.columns:
        raise KeyError(
            f"metric {metric!r} is not a column of "
            f"{output_dir / 'aggregated_metrics.parquet'}; available metric columns: "
            f"{sorted(c for c in aggregated.columns if c.endswith('_mean'))}"
        )

    other_factor_cols = sorted(
        c
        for c in aggregated.columns
        if isinstance(c, str) and c.startswith("factor_") and c != settling_factor
    )
    group_cols = [*other_factor_cols, settling_factor]

    grouped = aggregated.groupby(group_cols, dropna=False, sort=False)[metric].mean()
    result = grouped.reset_index()
    result = result.sort_values(by=group_cols, kind="stable").reset_index(drop=True)
    return result


def min_settling_report(
    amplitude: float,
    recovery_time_s: float,
    targets: tuple[float, ...] = (0.8, 0.95),
) -> dict[float, float]:
    """Minimum settling time (s) to recover each target fraction of baseline.

    Wraps :func:`forest_acoustics.disturbance.min_settling_time_s` (the
    instantaneous-recovery criterion, math-model doc §13) once per entry in
    ``targets`` -- the "minimum settling to recover 80%/95% of baseline
    calling activity" study output referenced by CLAUDE.md's disturbance
    priorities ("settling time", "recovery time").

    Args:
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds
            (``tau``).
        targets: desired instantaneous recovery levels, each in ``[0, 1)``.
            Larger targets require settling times at least as large as
            smaller targets (``min_settling_time_s`` is monotonically
            non-decreasing in ``target_fraction``), e.g. the ``0.95`` entry
            is always ``>=`` the ``0.8`` entry for the same ``amplitude`` /
            ``recovery_time_s``.

    Returns:
        Dict mapping each entry of ``targets`` to its required settling
        time in seconds (``>= 0``).
    """
    return {target: min_settling_time_s(target, amplitude, recovery_time_s) for target in targets}


def ignoring_disturbance_bias(
    aggregated: pd.DataFrame,
    *,
    factor: str = "factor_disturbance",
    on_level: str = "on",
    off_level: str = "off",
    metric: str = "occupancy_rmse_mean",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Bias introduced by disturbance, per remaining factor combination.

    Pivots ``aggregated`` on the disturbance on/off ``factor`` column and
    returns, for every remaining combination of factor levels (``group_cols``
    if given, otherwise every other ``factor_*`` column present), the
    ``metric`` value under ``on_level``, under ``off_level``, and their
    difference.

    Sign convention: ``bias = on - off``. A positive bias means the metric
    is *larger* with disturbance enabled than without it; for an error-like
    metric such as ``occupancy_rmse`` this means disturbance, if ignored by
    an analyst who only ever ran the ``off`` condition, would cause them to
    UNDERSTATE the true error by ``bias`` (they would report the smaller
    ``off`` value). For a metric where larger is better (e.g.
    ``richness_recall``), a negative bias means disturbance suppresses that
    metric relative to the disturbance-free baseline. Callers must interpret
    the sign in light of whether ``metric`` is an error (higher = worse) or
    a performance measure (higher = better); this function does not assume
    either.

    Robust to missing groups: if ``on_level`` or ``off_level`` is absent for
    a given combination of ``group_cols`` (e.g. the manifest did not run
    every disturbance level for every other factor combination), the
    corresponding ``on``/``off``/``bias`` values are ``NaN`` for that row
    rather than raising.

    Args:
        aggregated: an aggregated-metrics DataFrame (e.g.
            :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`
            output) containing ``factor`` and ``metric`` columns.
        factor: name of the disturbance on/off factor column, e.g.
            ``"factor_disturbance"``.
        on_level: the factor level meaning "disturbance enabled".
        off_level: the factor level meaning "disturbance disabled".
        metric: the (already-aggregated) metric column to compare.
        group_cols: factor columns identifying "the remaining factor
            combination" to compute one bias row per. If ``None`` (the
            default), every ``factor_*`` column in ``aggregated`` other than
            ``factor`` is used.

    Returns:
        DataFrame with columns ``[*group_cols, "on", "off", "bias"]``
        (``group_cols`` omitted entirely -- i.e. a single row -- if it is
        empty), sorted by ``group_cols``.

    Raises:
        KeyError: if ``factor`` or ``metric`` is not a column of
            ``aggregated``.
    """
    if factor not in aggregated.columns:
        raise KeyError(
            f"factor {factor!r} is not a column of the aggregated-metrics DataFrame; "
            f"available columns: {sorted(aggregated.columns)}"
        )
    if metric not in aggregated.columns:
        raise KeyError(
            f"metric {metric!r} is not a column of the aggregated-metrics DataFrame; "
            f"available metric columns: "
            f"{sorted(c for c in aggregated.columns if str(c).endswith('_mean'))}"
        )

    if group_cols is None:
        group_cols = sorted(
            c
            for c in aggregated.columns
            if isinstance(c, str) and c.startswith("factor_") and c != factor
        )

    if not group_cols:
        on_values = aggregated.loc[aggregated[factor] == on_level, metric]
        off_values = aggregated.loc[aggregated[factor] == off_level, metric]
        on = float(on_values.mean()) if len(on_values) else float("nan")
        off = float(off_values.mean()) if len(off_values) else float("nan")
        return pd.DataFrame([{"on": on, "off": off, "bias": on - off}])

    pivot = aggregated.pivot_table(
        index=group_cols,
        columns=factor,
        values=metric,
        aggfunc="mean",
    )
    pivot = pivot.reindex(columns=[on_level, off_level])
    pivot = pivot.rename(columns={on_level: "on", off_level: "off"})
    result = pivot.reset_index()
    result["bias"] = result["on"] - result["off"]
    result = result.sort_values(by=group_cols, kind="stable").reset_index(drop=True)
    return result

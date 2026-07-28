"""Priority-3 causal-ablation analysis: 2-level factorial main effects/interactions.

Implements the math-model doc's Priority-3 causal-ablation study
(CLAUDE.md "Priority 3: causal platform ablations" / experiment-matrix
§4.7-4.9): decompose a mobile platform's ecological error into the
contributions of explicit, individually switchable causal factors rather
than reporting only an aggregate platform ranking.

This module treats the Priority-3 study as an ordinary 2-level (2^k)
factorial design over :mod:`forest_acoustics.experiments.matrix`'s
``factor_<name>`` columns in an already-aggregated
``aggregated_metrics.parquet`` table (see
:func:`forest_acoustics.experiments.aggregation.aggregate_metrics`):
every included factor has exactly two levels in the manifest, each level
string is coded to -1 (low) or +1 (high), and the classic Yates
main-effect / interaction-effect formulas are applied per platform (and any
extra grouping columns).

Coding
------
For factor ``f`` with column ``factor_f`` in `aggregated`, the two distinct
level strings observed are mapped to a numeric "code" in ``{-1, +1}``:

- if ``level_map`` supplies an explicit ``{level_str: code}`` sub-mapping for
  ``f``, that mapping is used verbatim (both codes must be exactly -1 and
  +1, one of each);
- otherwise the two unique level strings are sorted lexicographically and
  the first is mapped to -1 (the "low" level), the second to +1 (the "high"
  level) -- e.g. ``"off"`` < ``"on"`` lexicographically, so ``"off" -> -1``,
  ``"on" -> +1``, matching the intuitive on/off sense of this study's
  `disturbance` and `masking` factors.

A factor with any number of levels other than exactly two is rejected: this
is a 2-level factorial analysis by construction (CLAUDE.md's broader
sensitivity-analysis machinery, e.g. Sobol indices, is the tool for
continuous or multi-level parameter studies).

Effect definitions
------------------
For a single factor ``A``, the coded regressor is ``code_A in {-1, +1}``.
The **main effect** of ``A`` is the classic 2-level factorial effect:

.. code-block:: text

    effect_A = mean(metric | code_A == +1) - mean(metric | code_A == -1)

i.e. the change in the response over the full high-minus-low contrast
(equivalently twice the coefficient of ``code_A`` in a linear model of
`metric` on the coded regressors, since the coded range spans 2 units).

For a pair of factors ``A``, ``B`` the **2-way interaction effect** uses
exactly the same contrast but on the elementwise product of their codes,
treated as a pseudo-factor ``AB``:

.. code-block:: text

    code_AB = code_A * code_B
    effect_AB = mean(metric | code_AB == +1) - mean(metric | code_AB == -1)

This is the standard 2^k design interaction-effect formula: ``code_AB``
partitions the four (A, B) corners of the square into the two diagonals
``{(+1,+1), (-1,-1)}`` (``code_AB = +1``) and ``{(+1,-1), (-1,+1)}``
(``code_AB = -1``), and `effect_AB` is the mean-response difference between
those two diagonals. When more than two factors are present, each main
effect and pairwise interaction is estimated by this same contrast,
marginalizing over (averaging across) every other factor -- the standard
assumption for a full or regular-fractional 2^k design.

Averaging is always done within each ``platform`` (and any extra
`group_cols`) group independently, so effects are never pooled across
platforms.

Scope note
----------
Only `RunConfig`-level causal switches are supported here (see
`configs/experiments/priority3_ablation.yaml`): behavioral disturbance
(`disturbance.enabled` / `disturbance.behavioral_suppression`) and acoustic
masking (`disturbance.masking`). Extending the same factorial machinery to
platform speed, endurance, or payload ablations is future work once those
knobs are exposed as `RunConfig`-level (rather than platform-config-file)
fields reachable by the matrix's deep-merge -- see the "settling" factor in
`configs/experiments/priority2_disturbance.yaml` for why a config-path-only
knob cannot be varied this way without one config file per level.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from forest_acoustics.io.results import read_parquet

__all__ = ["ablation_summary", "factorial_effects"]


def _factor_column(factor: str) -> str:
    return f"factor_{factor}"


def _code_map_for_factor(
    aggregated: pd.DataFrame,
    factor: str,
    level_map: dict[str, dict[str, int]] | None,
) -> dict[str, int]:
    column = _factor_column(factor)
    if column not in aggregated.columns:
        available = sorted(c for c in aggregated.columns if c.startswith("factor_"))
        raise KeyError(
            f"factor {factor!r} has no {column!r} column in `aggregated`; "
            f"available factor columns: {available}"
        )

    if level_map is not None and factor in level_map:
        mapping = dict(level_map[factor])
        codes = sorted(mapping.values())
        if codes != [-1, 1]:
            raise ValueError(
                f"level_map[{factor!r}] must map its two levels to exactly "
                f"-1 and +1 (one each), got {mapping!r}"
            )
        return mapping

    levels = sorted(str(v) for v in aggregated[column].dropna().unique())
    if len(levels) != 2:
        raise ValueError(
            f"factorial_effects is a 2-level analysis: factor {factor!r} "
            f"(column {column!r}) has {len(levels)} distinct level(s) "
            f"{levels!r}, expected exactly 2. Provide `level_map` to select "
            f"the two levels to contrast, or use the Sobol/global-"
            f"sensitivity machinery for multi-level or continuous factors."
        )
    return {levels[0]: -1, levels[1]: 1}


def factorial_effects(
    aggregated: pd.DataFrame,
    factors: Any,
    metric: str,
    *,
    level_map: dict[str, dict[str, int]] | None = None,
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """2-level factorial main effects and pairwise interactions of `factors`.

    `aggregated` is an aggregated-metrics table (e.g. the return value of
    :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`, or
    the parquet file it writes): it must have a ``platform`` column, a
    ``factor_<name>`` column for every name in `factors`, and the `metric`
    column (e.g. ``"occupancy_rmse_mean"``).

    Every factor in `factors` is coded to ``{-1, +1}`` (see module
    docstring "Coding"); every main effect (one per factor) and every
    pairwise interaction (one per 2-combination of `factors`) is computed
    per `platform` and, if given, per distinct combination of `group_cols`
    (extra grouping columns beyond ``platform``, e.g. other
    ``factor_<name>`` columns to hold fixed rather than marginalize over).

    Returns a tidy `pandas.DataFrame` with columns ``platform``,
    `group_cols` (if any), ``term`` (a factor name for a main effect, or
    ``"factorA:factorB"`` for an interaction, in the order `factors` were
    given), and ``effect`` (see module docstring "Effect definitions").
    Row order is deterministic: grouped by (`platform`, `group_cols`...) in
    first-seen order, then by `term` in the order main effects (as listed
    in `factors`) followed by interactions (as produced by
    ``itertools.combinations(factors, 2)``).

    Raises:
        KeyError: if `metric`, ``platform``, or any required
            ``factor_<name>`` column is missing from `aggregated`.
        ValueError: if any factor in `factors` does not have exactly two
            distinct level values in `aggregated` (and no override is
            supplied via `level_map`), or if a group has no rows on one
            side of a term's contrast.
    """
    factor_names = list(factors)
    if not factor_names:
        raise ValueError("factors must be non-empty")

    if "platform" not in aggregated.columns:
        raise KeyError("`aggregated` has no 'platform' column")
    if metric not in aggregated.columns:
        available = sorted(c for c in aggregated.columns if c.endswith("_mean"))
        raise KeyError(
            f"metric {metric!r} is not a column of `aggregated`; "
            f"available mean-metric columns: {available}"
        )

    group_cols = list(group_cols) if group_cols else []
    for col in group_cols:
        if col not in aggregated.columns:
            raise KeyError(f"group_cols entry {col!r} is not a column of `aggregated`")

    working = aggregated.copy()
    code_column_of: dict[str, str] = {}
    for factor in factor_names:
        code_map = _code_map_for_factor(working, factor, level_map)
        code_col = f"__code_{factor}"
        code_column_of[factor] = code_col
        working[code_col] = working[_factor_column(factor)].astype(str).map(code_map)
        if working[code_col].isna().any():
            unmapped = sorted(
                working.loc[working[code_col].isna(), _factor_column(factor)]
                .astype(str)
                .unique()
                .tolist()
            )
            raise ValueError(
                f"factor {factor!r}: level(s) {unmapped!r} present in "
                f"`aggregated` are not covered by the level coding {code_map!r}"
            )

    terms: list[tuple[str, ...]] = [(f,) for f in factor_names]
    terms.extend(combinations(factor_names, 2))

    grouping_cols = ["platform", *group_cols]
    rows: list[dict[str, object]] = []
    for group_key, group in working.groupby(grouping_cols, dropna=False, sort=False):
        key_values = group_key if isinstance(group_key, tuple) else (group_key,)
        group_identity = dict(zip(grouping_cols, key_values, strict=True))

        for term in terms:
            term_code = group[code_column_of[term[0]]].copy()
            for extra_factor in term[1:]:
                term_code = term_code * group[code_column_of[extra_factor]]

            high = group.loc[term_code == 1, metric]
            low = group.loc[term_code == -1, metric]
            if high.empty or low.empty:
                raise ValueError(
                    f"group {group_identity!r}, term {':'.join(term)!r}: "
                    f"need rows on both sides of the contrast, got "
                    f"{len(high)} at +1 and {len(low)} at -1"
                )

            rows.append(
                {
                    **group_identity,
                    "term": ":".join(term),
                    "effect": float(high.mean()) - float(low.mean()),
                }
            )

    return pd.DataFrame(rows, columns=[*grouping_cols, "term", "effect"])


def ablation_summary(
    experiment_dir: str | Path,
    *,
    factors: tuple[str, ...] = ("disturbance", "masking"),
    metric: str = "occupancy_rmse_mean",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """`factorial_effects` over ``<experiment_dir>/aggregated_metrics.parquet``.

    Thin, disk-reading convenience wrapper: reads the aggregated-metrics
    table written by
    :func:`forest_acoustics.experiments.aggregation.aggregate_metrics`
    (e.g. as part of a Priority-3 ablation manifest run, see
    `configs/experiments/priority3_ablation.yaml`) and hands it to
    :func:`factorial_effects` unchanged, along with `factors`, `metric`,
    and `group_cols`.

    Raises:
        FileNotFoundError: if ``<experiment_dir>/aggregated_metrics.parquet``
            does not exist.
        KeyError: if `metric` or any ``factor_<name>`` column for `factors`
            is absent from the aggregated table (see
            :func:`factorial_effects`).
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
    return factorial_effects(aggregated, factors, metric, group_cols=group_cols)

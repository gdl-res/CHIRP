"""Compare the corrected (v2) and legacy (v1) models at matched settings.

Produces the WP8 / Gate-7 review artifact required by
CORRECTIVE_IMPLEMENTATION_PLAN_REVISED.md section 17 ("corrected comparison
output"): for every cell and headline metric,

    legacy winner, corrected winner, paired effect, confidence interval,
    probability best, practical-equivalence status, reason for change.

Inputs are the paired manifests written by the WP8 generator: for each Stage-C
stem, ``results/corrected_v2/corrected_<stem>`` (science_model_version v2) and
``results/corrected_v2/legacyref_<stem>`` (legacy_v1) run the *same* factor
grid, so a winner change is attributable to the model rather than to a
different scenario.

Two asymmetries are deliberate and are what the columns mean:

* The corrected run is **paired** -- every platform in a cell observed one
  shared latent truth per replication -- so its effect, interval and
  probability-best come from per-block differences. The legacy run cannot be
  paired (its platforms saw independent realizations), so its winner is a
  comparison of cell means. Reporting the legacy winner as a mean and the
  corrected winner as a paired contrast is not an inconsistency; it is the
  precision the corrected model buys.
* ``reason_for_change`` is a *diagnostic*, not a causal claim: it names the
  platform whose metric moved most between models, which is where to look, not
  why it moved.

Usage: python scripts/compare_corrected.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forest_acoustics.experiments.paired import (
    is_headline_metric,
    paired_comparison,
    probability_best,
)
from forest_acoustics.io import read_parquet

ROOT = Path("results/corrected_v2")
STEMS = ["c_t1", "c_t2", "c_t5", "c_t6", "c_propagation"]

#: metric -> (higher_is_better, practical-equivalence threshold)
#:
#: The thresholds are explicit scientific judgements, not derived quantities:
#: differences smaller than these are reported as ties rather than awarded to
#: whichever platform won by a hair. They are stated here so a reviewer can
#: disagree with a number rather than with a hidden default.
METRICS: dict[str, tuple[bool, float]] = {
    "support_richness_recall": (True, 0.02),
    "richness_recall": (True, 0.02),
    "rare_species_detection_probability": (True, 0.02),
    "source_recall": (True, 0.02),
    "occupancy_rmse": (False, 0.01),
    "occupancy_map_rmse": (False, 0.01),
    "support_occupancy_rmse": (False, 0.01),
    "false_absence_rate": (False, 0.02),
    # Vertical structure, per stratum and in absolute terms (plan section 13.1)
    # rather than through a canopy/ground ratio.
    "ground_richness_recall": (True, 0.02),
    "understory_richness_recall": (True, 0.02),
    "mid_canopy_richness_recall": (True, 0.02),
    "high_canopy_richness_recall": (True, 0.02),
    "vertical_guild_bias": (False, 0.02),
}

#: Metrics reported but barred from headline platform-selection claims *in the
#: corrected model*, on top of `paired.HEADLINE_EXCLUDED_METRICS`.
#:
#: `richness_recall` and `occupancy_rmse` are evaluated over each platform's own
#: sampled support cells, so their denominators are properties of the sampling
#: design rather than of the shared truth; under multi-receiver observation
#: `richness_recall` can even exceed 1 (see `simulation/history.py`). They stay
#: in the table because they are the legacy program's headline metrics and the
#: comparison has to show what happened to them -- but the corrected headline
#: claims belong to their support-grid counterparts.
SUBSET_SCOPED_METRICS = frozenset(
    {
        "richness_recall",
        "occupancy_rmse",
        # A difference of two ratios, each with a zero-denominator fallback: it
        # returned -inf in 0.8% of corrected UGV replications, and a single
        # infinity decides a cell mean on its own. The per-stratum recalls above
        # carry the vertical conclusion instead (plan section 4.10 / 13.1).
        "vertical_guild_bias",
    }
)

#: Platform identity for grouping. `factor_platform` is the manifest identity
#: (ugv vs ugv_array share the engine `platform` label) -- the legacy program's
#: analysis bug was grouping on the engine column instead.
PLATFORM_COL = "factor_platform"


def _cell_columns(frame: pd.DataFrame) -> list[str]:
    """Factor columns that define a cell, i.e. all of them except platform."""
    return sorted(c for c in frame.columns if c.startswith("factor_") and c != PLATFORM_COL)


def _load(stem: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    out = []
    for prefix in ("corrected", "legacyref"):
        path = ROOT / f"{prefix}_{stem}" / "replication_metrics.parquet"
        out.append(read_parquet(path) if path.exists() else None)
    return out[0], out[1]


def _completed(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows that actually produced a survey.

    An infeasible platform (its native survey cannot fit under the cap) is
    excluded from winner selection rather than counted as a loss with NaN
    metrics -- being unable to run is reported in `infeasibility`, not folded
    into a metric mean.
    """
    if "status" not in frame.columns:
        return frame
    return frame[frame["status"] == "completed"]


def _platform_means(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Per-platform mean of ``metric`` over its finite values only.

    Non-finite values are dropped *before* averaging, not after. Ratio-derived
    metrics take a zero-denominator fallback of +/-inf in a small fraction of
    replications, and a single infinity in a 30-replication cell makes that
    platform's mean infinite -- which would decide the cell on its own.
    """
    finite = frame[np.isfinite(frame[metric].to_numpy(dtype=float))]
    if finite.empty:
        return pd.Series(dtype=float)
    return finite.groupby(PLATFORM_COL)[metric].mean()


def _mean_winner(frame: pd.DataFrame, metric: str, higher: bool) -> tuple[str | None, float]:
    """Best platform by cell mean, and the gap to the runner-up."""
    means = _platform_means(frame, metric)
    means = means[np.isfinite(means)]
    if means.empty:
        return None, float("nan")
    ordered = means.sort_values(ascending=not higher)
    winner = str(ordered.index[0])
    if len(ordered) < 2:
        return winner, float("nan")
    gap = float(abs(ordered.iloc[0] - ordered.iloc[1]))
    return winner, gap


def _infeasibility(frame: pd.DataFrame) -> dict[str, float]:
    """Share of replications each platform could not run, by platform."""
    if "status" not in frame.columns:
        return {}
    share = frame.assign(_bad=(frame["status"] != "completed").astype(float))
    return share.groupby(PLATFORM_COL)["_bad"].mean().round(3).to_dict()


def _compare_cell(
    corrected: pd.DataFrame,
    legacy: pd.DataFrame | None,
    metric: str,
    higher: bool,
    threshold: float,
    seed: int,
) -> dict[str, object] | None:
    corrected_ok = _completed(corrected)
    if corrected_ok.empty or metric not in corrected_ok.columns:
        return None

    corrected_winner, _ = _mean_winner(corrected_ok, metric, higher)
    if corrected_winner is None:
        return None

    # Paired contrast: winner vs its closest rival, on matched blocks.
    means = _platform_means(corrected_ok, metric)
    means = means[np.isfinite(means)].sort_values(ascending=not higher)
    runner_up = str(means.index[1]) if len(means) > 1 else None

    if runner_up is not None:
        contrast = paired_comparison(
            corrected_ok,
            metric,
            corrected_winner,
            runner_up,
            higher_is_better=higher,
            equivalence_threshold=threshold,
            seed=seed,
            platform_column=PLATFORM_COL,
        )
        effect = contrast.mean_difference
        ci_low, ci_high = contrast.ci_low, contrast.ci_high
        n_pairs = contrast.n_pairs
        equivalent = contrast.practically_equivalent
    else:
        effect = ci_low = ci_high = float("nan")
        n_pairs = 0
        equivalent = False

    p_best = probability_best(
        corrected_ok, metric, higher_is_better=higher, platform_column=PLATFORM_COL
    )
    probability_winner_best = float(p_best.get(corrected_winner, float("nan")))

    legacy_winner: str | None = None
    legacy_gap = float("nan")
    if legacy is not None:
        legacy_ok = _completed(legacy)
        if not legacy_ok.empty and metric in legacy_ok.columns:
            legacy_winner, legacy_gap = _mean_winner(legacy_ok, metric, higher)

    return {
        "metric": metric,
        "higher_is_better": higher,
        "legacy_winner": legacy_winner,
        "legacy_margin": legacy_gap,
        "corrected_winner": corrected_winner,
        "corrected_runner_up": runner_up,
        "paired_effect": effect,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_pairs": n_pairs,
        "probability_winner_best": probability_winner_best,
        "practically_equivalent": equivalent,
        "equivalence_threshold": threshold,
        "winner_changed": bool(
            legacy_winner is not None and legacy_winner != corrected_winner
        ),
        "headline_metric": is_headline_metric(metric) and metric not in SUBSET_SCOPED_METRICS,
    }


def _platform_shift(
    corrected: pd.DataFrame, legacy: pd.DataFrame | None, metric: str
) -> pd.DataFrame:
    """Per-platform metric means under each model, and their difference."""
    c = _platform_means(_completed(corrected), metric).rename("corrected_mean")
    if legacy is None or metric not in legacy.columns:
        frame = c.to_frame().assign(legacy_mean=np.nan)
    else:
        legacy_mean = _platform_means(_completed(legacy), metric).rename("legacy_mean")
        frame = pd.concat([c, legacy_mean], axis=1)
    frame["shift"] = frame["corrected_mean"] - frame["legacy_mean"]
    return frame.reset_index().assign(metric=metric)


def _reason(row: pd.Series, shifts: pd.DataFrame) -> str:
    """Where to look for why a winner changed (diagnostic, not causation)."""
    if not row["winner_changed"]:
        return ""
    relevant = shifts[shifts["metric"] == row["metric"]].dropna(subset=["shift"])
    if relevant.empty:
        return "no matched legacy run for this metric"
    moved = relevant.reindex(relevant["shift"].abs().sort_values(ascending=False).index)
    top = moved.iloc[0]
    direction = "improved" if (top["shift"] > 0) == bool(row["higher_is_better"]) else "worsened"
    return (
        f"largest model shift: {top[PLATFORM_COL]} {direction} by "
        f"{abs(top['shift']):.3g} under the corrected model"
    )


def compare_stem(stem: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    corrected, legacy = _load(stem)
    if corrected is None:
        return pd.DataFrame(), pd.DataFrame()

    cell_cols = _cell_columns(corrected)
    rows: list[dict[str, object]] = []
    shift_rows: list[pd.DataFrame] = []

    for seed, (key, group) in enumerate(corrected.groupby(cell_cols, dropna=False, sort=True)):
        key_tuple = key if isinstance(key, tuple) else (key,)
        cell = dict(zip(cell_cols, key_tuple, strict=True))

        legacy_group = None
        if legacy is not None:
            mask = np.ones(len(legacy), dtype=bool)
            for column, value in cell.items():
                mask &= legacy[column].to_numpy() == value
            legacy_group = legacy[mask]
            if legacy_group.empty:
                legacy_group = None

        cell_shifts = pd.concat(
            [_platform_shift(group, legacy_group, m) for m in METRICS if m in group.columns],
            ignore_index=True,
        )
        for column, value in cell.items():
            cell_shifts[column] = value
        shift_rows.append(cell_shifts)

        infeasible = _infeasibility(group)
        for metric, (higher, threshold) in METRICS.items():
            if metric not in group.columns:
                continue
            record = _compare_cell(group, legacy_group, metric, higher, threshold, seed)
            if record is None:
                continue
            record.update(cell)
            record["infeasibility"] = str(infeasible)
            record["reason_for_change"] = _reason(pd.Series(record), cell_shifts)
            rows.append(record)

    comparison = pd.DataFrame(rows)
    shifts = pd.concat(shift_rows, ignore_index=True) if shift_rows else pd.DataFrame()
    return comparison, shifts


def _summarize(stem: str, comparison: pd.DataFrame) -> list[str]:
    if comparison.empty:
        return [f"## {stem}: (missing)", ""]

    headline = comparison[comparison["headline_metric"]]
    n_cells = comparison.drop(columns=["metric"]).shape[0]
    lines = [
        f"## {stem}",
        "",
        f"- comparisons: {len(comparison)} (cell x metric), "
        f"{headline['winner_changed'].sum()} headline winner changes",
        f"- corrected winners: {headline['corrected_winner'].value_counts().to_dict()}",
        f"- legacy winners:    {headline['legacy_winner'].value_counts(dropna=True).to_dict()}",
        f"- practically equivalent (tie): {int(headline['practically_equivalent'].sum())}"
        f" of {len(headline)}",
    ]
    del n_cells

    changed = headline[headline["winner_changed"]]
    if not changed.empty:
        flips = (
            changed.groupby(["metric", "legacy_winner", "corrected_winner"])
            .size()
            .sort_values(ascending=False)
            .head(10)
        )
        lines.append("- most common winner flips (metric, legacy -> corrected):")
        for (metric, was, now), count in flips.items():
            lines.append(f"    - {metric}: {was} -> {now} ({count} cells)")
    lines.append("")
    return lines


def main() -> None:
    analysis = ROOT / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Corrected (v2) vs legacy (v1) — reduced validation program",
        "",
        "Summary table only. The full account of the model, the experimental",
        "design, the results and their limitations is",
        "`docs/corrected_model_report.md`.",
        "",
        "Generated by `scripts/compare_corrected.py`. Both models ran the same",
        "factor grids (`configs/experiments/{corrected,legacyref}_*.yaml`).",
        "Winner changes are model effects, not scenario effects.",
        "",
        "Corrected winners come from paired blocks (one shared latent truth per",
        "replication); legacy winners are cell means, which is all the legacy",
        "model supports. `practically_equivalent` marks cells where the winner's",
        "margin is inside the documented threshold — read those as ties.",
        "",
    ]

    for stem in STEMS:
        comparison, shifts = compare_stem(stem)
        if not comparison.empty:
            comparison.to_parquet(analysis / f"{stem}_comparison.parquet")
            shifts.to_parquet(analysis / f"{stem}_platform_shift.parquet")
        lines.extend(_summarize(stem, comparison))

    readme = ROOT / "README.md"
    readme.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {readme} and {analysis}/*.parquet")


if __name__ == "__main__":
    main()

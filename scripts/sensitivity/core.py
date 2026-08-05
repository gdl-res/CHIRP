"""Loading, joining and paired summarization for the sensitivity program.

The pairing, bootstrap and probability-best primitives are
:mod:`forest_acoustics.experiments.paired`, reused unchanged. What is new here
is everything around them:

* **Loading a manifest family.** Each analysis runs its comparator platforms in
  a reference manifest and each swept mechanism in its own, then joins them on
  ``truth_id``. That join is the program's main compute saving and its main
  hazard, so it is done in one place, with assertions.

* **Retaining infeasible runs.** ``scripts/compare_corrected.py`` filters to
  ``status == "completed"`` before computing anything, which is right for a
  model-versus-model comparison and wrong here: Analysis 4's whole subject is
  the runs that did not complete. Conditional means still exclude them --
  averaging a metric a platform never produced is meaningless -- but they stay
  in the feasibility denominator, and a computational failure is never counted
  as platform infeasibility.

* **Equivalence as an explicit parameter.** Analysis 5 sweeps the practical-
  equivalence threshold, so no function here may carry a default one.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forest_acoustics.experiments.paired import (
    paired_differences,
    probability_best,
)

from .design import CONTEXT_ATTRIBUTES, PLATFORM_LABELS
from .qc import PLATFORM_COL, CheckResult, check_no_duplicate_platform_rows

__all__ = [
    "ECOLOGICAL_METRICS",
    "HIGHER_IS_BETTER",
    "PLATFORM_COL",
    "PairedRow",
    "add_context_attributes",
    "attach_reference",
    "context_columns",
    "effective_metric",
    "feasibility_table",
    "load_family",
    "load_manifest_results",
    "paired_rows",
    "platform_label",
    "probability_best_frame",
]

#: The four ecological responses the specification names, reported separately.
#: Occupancy metrics are deliberately absent: in the corrected pilot every
#: platform's fitted occupancy model scored worse than a constant predictor at
#: the base rate, so those metrics cannot carry a platform claim.
ECOLOGICAL_METRICS: tuple[str, ...] = (
    "support_richness_recall",
    "rare_species_detection_probability",
    "false_absence_rate",
    "source_recall",
)

HIGHER_IS_BETTER: dict[str, bool] = {
    # Not an ecological response, and never a basis for platform selection --
    # more detections of the same guild is not better inference. Reported in the
    # propagation analysis because the question there is whether attenuation
    # changes ordering as well as absolute detection level.
    "n_detections": True,
    "support_richness_recall": True,
    "rare_species_detection_probability": True,
    "false_absence_rate": False,
    "source_recall": True,
}

#: Row status meaning the platform ran to completion. The other two are
#: `infeasible` (the platform could not do this survey -- a measurement) and
#: `failed` (the software could not run this cell -- a defect). They must never
#: be pooled.
COMPLETED = "completed"


def platform_label(level: str) -> str:
    """Manuscript-facing platform name for a manifest platform level."""
    return PLATFORM_LABELS.get(level, level)


def load_manifest_results(results_root: str | Path, name: str) -> pd.DataFrame:
    """Read one manifest's replication table, tagged with its manifest name."""
    path = Path(results_root) / name / "replication_metrics.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- has `forest-acoustics run-experiment "
            f"configs/experiments/{name}.yaml` been run?"
        )
    frame = pd.read_parquet(path)
    frame["manifest"] = name
    return frame


def load_family(results_root: str | Path, names: Iterable[str]) -> pd.DataFrame:
    """Concatenate several manifests' replication tables."""
    frames = [load_manifest_results(results_root, name) for name in names]
    return pd.concat(frames, ignore_index=True, sort=False)


def context_columns(frame: pd.DataFrame) -> list[str]:
    """The factor columns present, excluding the platform identity.

    Every groupby in this module lists these explicitly. Pooling across a factor
    that was varied is the failure mode the specification calls out by name, and
    an explicit column list is what makes it visible in review.
    """
    return sorted(
        column
        for column in frame.columns
        if column.startswith("factor_") and column != PLATFORM_COL
    )


def add_context_attributes(frame: pd.DataFrame) -> pd.DataFrame:
    """Expand ``factor_context`` into its community/area/... attributes.

    Contexts are encoded as a single factor because the full cross of their
    attributes is unaffordable; this puts the attributes back for faceting, from
    the same definition the manifests were generated from.
    """
    if "factor_context" not in frame.columns:
        return frame
    attributes = pd.DataFrame.from_dict(CONTEXT_ATTRIBUTES, orient="index")
    attributes.index.name = "factor_context"
    attributes = attributes.add_prefix("context_")
    return frame.merge(attributes, how="left", left_on="factor_context", right_index=True)


def attach_reference(
    sweep: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    sweep_factors: Sequence[str],
) -> tuple[pd.DataFrame, list[CheckResult]]:
    """Broadcast nominal comparator rows across a sweep's factor levels.

    The reference platforms were run once per latent truth; the sweep varies
    parameters that do not enter the truth digest. So for each of the sweep's
    factor-level combinations, the reference rows observing the same truth
    *under the same shared conditions* are the correct comparators, and are
    replicated across levels rather than re-simulated.

    The join key is ``truth_id`` **plus every factor both frames share** --
    context, vegetation attenuation, duration, disturbance. ``truth_id`` alone
    is not sufficient and quietly duplicates: the truth digest covers only the
    environment, community, duration, support grid and master seed, so a single
    truth is observed at *every* level of any factor outside that set. Joining
    on the truth alone would pair a sweep row at one attenuation with reference
    rows at both.

    Returns the combined frame and the checks that guard it: the reference must
    cover every truth the sweep produced (a missing truth means the manifests
    disagree about seed or replication count, which otherwise fails silently as
    an empty comparison), and the result must contain no duplicated
    ``(truth, platform, level)`` key.
    """
    checks: list[CheckResult] = []

    swept = set(sweep_factors)
    shared = sorted(
        column
        for column in set(sweep.columns) & set(reference.columns)
        if column.startswith("factor_") and column != PLATFORM_COL and column not in swept
    )
    join_keys = ["truth_id", *shared]

    sweep_truths = set(sweep["truth_id"].unique())
    missing = sweep_truths - set(reference["truth_id"].unique())
    checks.append(
        CheckResult(
            "reference covers the sweep's truths",
            not missing,
            (
                f"{len(sweep_truths)} truths, all present in the reference; "
                f"joined on {join_keys}"
                if not missing
                else f"{len(missing)} of {len(sweep_truths)} sweep truths absent "
                "from the reference; check master_seed and replications"
            ),
            {"n_missing": len(missing), "join_keys": join_keys},
        )
    )

    # One row per (join key, sweep level) the sweep actually produced; merging
    # the reference onto it replicates each comparator exactly once per level.
    targets = sweep[[*join_keys, *sweep_factors]].drop_duplicates()
    broadcast = reference.merge(targets, how="inner", on=join_keys)
    combined = pd.concat([sweep, broadcast], ignore_index=True, sort=False)

    checks.append(
        check_no_duplicate_platform_rows(
            combined, extra_keys=[*shared, *sweep_factors]
        )
    )
    return combined, checks


def _completed(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows whose platform actually produced a survey.

    Conditional metric means are taken over these. Feasibility rates are not --
    see :func:`feasibility_table`, which keeps the full denominator.
    """
    if "status" not in frame.columns:
        return frame
    return frame[frame["status"] == COMPLETED]


@dataclass(frozen=True)
class PairedRow:
    """One platform contrast, in one scenario cell, on one metric."""

    metric: str
    platform_a: str
    platform_b: str
    n_pairs: int
    mean_difference: float
    ci_low: float
    ci_high: float
    probability_a_better: float


def _bootstrap_ci(
    values: np.ndarray, *, n_boot: int, alpha: float, seed: int
) -> tuple[float, float]:
    """Percentile bootstrap over matched blocks.

    Resamples the per-``truth_id`` difference vector, so a draw takes or leaves
    a whole block. Resampling rows instead would break the pairing the whole
    design exists to exploit.
    """
    if values.size == 0:
        return float("nan"), float("nan")
    if values.size == 1:
        return float(values[0]), float(values[0])
    gen = np.random.default_rng(seed)
    draws = gen.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return (
        float(np.quantile(draws, alpha / 2.0)),
        float(np.quantile(draws, 1.0 - alpha / 2.0)),
    )


def paired_rows(
    frame: pd.DataFrame,
    *,
    cell_columns: Sequence[str],
    metrics: Sequence[str] = ECOLOGICAL_METRICS,
    contrasts: Sequence[tuple[str, str]] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired contrasts for every (cell, metric, platform pair).

    `cell_columns` must list every factor that was varied; the caller states it
    explicitly so that an accidental pool shows up as a missing column name in
    review rather than as a quietly-averaged mean.

    No equivalence verdict is attached. Classification is a separate, explicit
    step (Analysis 5 sweeps its threshold), so this returns the effect and its
    uncertainty and leaves the judgement to the caller.
    """
    completed = _completed(frame)
    rows: list[dict[str, object]] = []

    for cell_index, (cell_key, cell) in enumerate(completed.groupby(list(cell_columns))):
        keys = cell_key if isinstance(cell_key, tuple) else (cell_key,)
        present = sorted(cell[PLATFORM_COL].unique())
        pairs = contrasts or [
            (a, b) for i, a in enumerate(present) for b in present[i + 1 :]
        ]
        for metric in metrics:
            if metric not in cell.columns:
                continue
            higher = HIGHER_IS_BETTER[metric]
            for platform_a, platform_b in pairs:
                if platform_a not in present or platform_b not in present:
                    continue
                differences = paired_differences(
                    cell, metric, platform_a, platform_b, platform_column=PLATFORM_COL
                )
                values = np.asarray(differences, dtype=float)
                if values.size == 0:
                    continue
                mean = float(values.mean())
                low, high = _bootstrap_ci(
                    values, n_boot=n_boot, alpha=alpha, seed=seed + cell_index
                )
                wins = values > 0 if higher else values < 0
                rows.append(
                    {
                        **dict(zip(cell_columns, keys, strict=True)),
                        "metric": metric,
                        "higher_is_better": higher,
                        "platform_a": platform_a,
                        "platform_b": platform_b,
                        "n_pairs": int(values.size),
                        "mean_difference": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "probability_a_better": float(
                            np.count_nonzero(wins) / values.size
                        ),
                        "bootstrap_seed": seed + cell_index,
                        "n_boot": n_boot,
                    }
                )
    return pd.DataFrame(rows)


def probability_best_frame(
    frame: pd.DataFrame,
    *,
    cell_columns: Sequence[str],
    metrics: Sequence[str] = ECOLOGICAL_METRICS,
) -> pd.DataFrame:
    """Per-cell probability that each platform is the best, ties split evenly."""
    completed = _completed(frame)
    rows: list[dict[str, object]] = []
    for cell_key, cell in completed.groupby(list(cell_columns)):
        keys = cell_key if isinstance(cell_key, tuple) else (cell_key,)
        for metric in metrics:
            if metric not in cell.columns:
                continue
            shares = probability_best(
                cell,
                metric,
                higher_is_better=HIGHER_IS_BETTER[metric],
                platform_column=PLATFORM_COL,
            )
            n_blocks = int(cell["truth_id"].nunique())
            for platform, share in shares.items():
                rows.append(
                    {
                        **dict(zip(cell_columns, keys, strict=True)),
                        "metric": metric,
                        PLATFORM_COL: platform,
                        "probability_best": float(share),
                        "n_blocks": n_blocks,
                    }
                )
    return pd.DataFrame(rows)


def feasibility_table(
    frame: pd.DataFrame,
    *,
    cell_columns: Sequence[str],
    metrics: Sequence[str] = ECOLOGICAL_METRICS,
) -> pd.DataFrame:
    """Two-part feasibility reporting: `P(feasible)` and `E[M | feasible]`.

    The feasibility denominator is every replication the platform attempted,
    including the ones it could not complete. Conditional means use only the
    completed ones, and carry their own denominator so no reported mean has an
    unknown `n`. Computational failures are counted and reported separately
    rather than being folded into platform infeasibility.
    """
    rows: list[dict[str, object]] = []
    group_columns = [*cell_columns, PLATFORM_COL]
    for cell_key, cell in frame.groupby(group_columns):
        keys = cell_key if isinstance(cell_key, tuple) else (cell_key,)
        status = cell["status"] if "status" in cell.columns else pd.Series(dtype=object)
        n_total = int(len(cell))
        n_failed = int((status == "failed").sum())
        n_infeasible = int((status == "infeasible").sum())
        n_completed = int((status == COMPLETED).sum())
        # A software failure is not evidence about the platform, so it leaves
        # the feasibility denominator rather than counting against it.
        n_attempted = n_total - n_failed

        row: dict[str, object] = {
            **dict(zip(group_columns, keys, strict=True)),
            "n_replications": n_total,
            "n_completed": n_completed,
            "n_infeasible": n_infeasible,
            "n_failed": n_failed,
            "p_feasible": (n_completed / n_attempted) if n_attempted else float("nan"),
            "infeasible_reasons": "; ".join(
                sorted(
                    reason
                    for reason in cell.get("infeasible_reason", pd.Series(dtype=object))
                    .dropna()
                    .unique()
                    if reason
                )
            ),
        }
        completed = cell[status == COMPLETED] if len(status) else cell
        for metric in metrics:
            if metric not in cell.columns:
                continue
            values = pd.to_numeric(completed[metric], errors="coerce").dropna()
            row[f"{metric}__conditional_mean"] = (
                float(values.mean()) if len(values) else float("nan")
            )
            row[f"{metric}__n"] = int(len(values))
        rows.append(row)
    return pd.DataFrame(rows)


def effective_metric(
    frame: pd.DataFrame, metric: str, *, higher_is_better: bool
) -> pd.Series:
    """Feasibility-adjusted metric: an infeasible mission yields no information.

    A decision convention, not an ecological observation, and labelled as such
    wherever it is reported. For a higher-is-better metric an infeasible run
    scores 0; for the false-absence rate it scores 1, via
    ``effective_FAR = 1 - I(feasible) * (1 - FAR)``.
    """
    feasible = (frame["status"] == COMPLETED).astype(float)
    values = pd.to_numeric(frame[metric], errors="coerce")
    if higher_is_better:
        return feasible * values.fillna(0.0)
    return 1.0 - feasible * (1.0 - values.fillna(1.0))

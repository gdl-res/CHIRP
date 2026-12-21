"""The paper_v1 attrition-threshold table.

Shared by ``scripts/paper/refine.py``, which reads the crossover brackets to
decide where to add levels, and by ``scripts/analyze_paper_v1.py``, which
reports the final thresholds. One builder so the refinement loop and the
reported result cannot disagree about where a crossover sits.

Attrition is a static-station property, so the mobile arms are simulated once
per duration and broadcast across every attrition level by ``truth_id``. Every
level is therefore compared against the *same* latent truths, which is what
makes a crossover a statement about attrition rather than about which worlds
happened to be drawn.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity.core import attach_reference, contrast_table, load_manifest_results  # noqa: E402
from sensitivity.qc import CheckResult, check_paired_truth_within_groups  # noqa: E402

from paper import design  # noqa: E402

RESULTS = REPO / "results" / "paper_v1"

CELL_COLUMNS = ["factor_duration", "factor_context", "factor_attrition"]

#: Two percentage points on a 0-1 response scale. A stated convention, not a
#: biological constant; the equivalence-sensitivity analysis reports what
#: changes if it is moved.
DEFAULT_EQUIVALENCE = 0.02
N_BOOT = 2000
BOOTSTRAP_SEED = design.STRESS_SEED


def _refinement_manifests(duration: str) -> list[str]:
    """Every refinement manifest written for `duration`, in round order."""
    pattern = f"paper_a_refine_{duration}_r*"
    return sorted(p.name for p in RESULTS.glob(pattern) if p.is_dir())


def attrition_frame(
    durations: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[CheckResult]]:
    """Screening plus every refinement round, joined to the mobile comparators."""
    durations = list(durations or design.ATTRITION_DURATIONS)
    checks: list[CheckResult] = []
    frames: list[pd.DataFrame] = []

    for duration in durations:
        try:
            reference = load_manifest_results(RESULTS, f"paper_a_reference_{duration}")
            sweep = load_manifest_results(RESULTS, f"paper_a_attrition_{duration}")
        except FileNotFoundError as exc:
            checks.append(CheckResult("attrition inputs present", False, str(exc)))
            continue

        # Refinement rounds are additional attrition levels on the same truths,
        # so they concatenate onto the screening sweep rather than forming a
        # separate analysis.
        for name in _refinement_manifests(duration):
            sweep = pd.concat(
                [sweep, load_manifest_results(RESULTS, name)], ignore_index=True, sort=False
            )

        combined, family_checks = attach_reference(
            sweep, reference, sweep_factors=["factor_attrition"]
        )
        checks.extend(family_checks)
        checks.append(check_paired_truth_within_groups(combined))
        frames.append(combined)

    if not frames:
        return pd.DataFrame(), checks
    return pd.concat(frames, ignore_index=True, sort=False), checks


def annotate_crossovers(table: pd.DataFrame, *, cell_columns: Sequence[str]) -> pd.DataFrame:
    """Mark where a contrast's mean paired difference changes sign.

    Annotated on the row *below* the change, so a crossover is reported as the
    interval ``(this rate, next rate)`` rather than as a point the grid cannot
    support. ``crossover_bracket_width`` is what the refinement loop drives
    below its target.

    Alongside the sign change, three further transitions the specification asks
    for: entering the practical-equivalence band, and the probability that the
    mobile platform is best crossing 0.5 and 0.8. Each is likewise an interval.
    """
    group_columns = [c for c in cell_columns if c != "factor_attrition"] + [
        "metric",
        "platform_a",
        "platform_b",
    ]
    table = table.copy()
    table["sign_change_to_next"] = False
    table["next_attrition_rate"] = np.nan
    for column in (
        "enters_equivalence_to_next",
        "p_best_b_crosses_50_to_next",
        "p_best_b_crosses_80_to_next",
    ):
        table[column] = False

    for _, group in table.groupby(group_columns, dropna=False):
        ordered = group.sort_values("attrition_rate_per_day")
        differences = ordered["mean_difference"].to_numpy()
        rates = ordered["attrition_rate_per_day"].to_numpy()
        threshold = float(ordered["equivalence_threshold"].iloc[0])
        equivalent = np.abs(differences) <= threshold
        probability = ordered.get("probability_best_b")
        probability = (
            probability.to_numpy() if probability is not None else np.full(len(ordered), np.nan)
        )

        for i in range(len(ordered) - 1):
            if np.isfinite(differences[i]) and np.isfinite(differences[i + 1]):
                if np.sign(differences[i]) != np.sign(differences[i + 1]):
                    table.loc[ordered.index[i], "sign_change_to_next"] = True
                    table.loc[ordered.index[i], "next_attrition_rate"] = rates[i + 1]
            if not equivalent[i] and equivalent[i + 1]:
                table.loc[ordered.index[i], "enters_equivalence_to_next"] = True
            for level, column in (
                (0.5, "p_best_b_crosses_50_to_next"),
                (0.8, "p_best_b_crosses_80_to_next"),
            ):
                if (
                    np.isfinite(probability[i])
                    and np.isfinite(probability[i + 1])
                    and probability[i] <= level < probability[i + 1]
                ):
                    table.loc[ordered.index[i], column] = True

    table["crossover_bracket_width"] = (
        table["next_attrition_rate"] - table["attrition_rate_per_day"]
    )
    return table


def attrition_table(
    durations: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[CheckResult]]:
    """The full contrast table with the attrition axis as a number, annotated."""
    frame, checks = attrition_frame(durations)
    if frame.empty:
        return frame, checks

    table = contrast_table(
        frame,
        cell_columns=CELL_COLUMNS,
        equivalence_threshold=DEFAULT_EQUIVALENCE,
        n_boot=N_BOOT,
        seed=BOOTSTRAP_SEED,
    )
    if table.empty:
        return table, checks

    # The probability as a number, so a crossover can be located on a
    # continuous axis rather than between two level names. Read back from the
    # realized column where possible, so the axis reflects what the run used
    # rather than what the manifest asked for.
    realized = (
        frame.groupby("factor_attrition")["realized_attrition_rate_per_day"].first().to_dict()
    )
    table["attrition_rate_per_day"] = table["factor_attrition"].map(realized)
    missing = table["attrition_rate_per_day"].isna()
    if missing.any():
        checks.append(
            CheckResult(
                "every attrition level has a realized rate",
                False,
                f"{int(missing.sum())} rows could not resolve a realized attrition rate",
            )
        )

    table = table.sort_values(
        [
            *[c for c in CELL_COLUMNS if c != "factor_attrition"],
            "metric",
            "platform_a",
            "platform_b",
            "attrition_rate_per_day",
        ]
    )
    return annotate_crossovers(table, cell_columns=CELL_COLUMNS), checks

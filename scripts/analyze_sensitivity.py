"""Build the platform-sensitivity analysis tables.

    python scripts/analyze_sensitivity.py
    python scripts/analyze_sensitivity.py --only uav_noise_dwell attrition

Reads the replication tables under ``results/platform_sensitivity_v1`` and
writes ``analysis/platform_sensitivity_v1/data/*.csv``, one file per analysis,
plus ``quality_control.md``. Writes nothing under ``results/``.

Every table is contrast-oriented: one row per (scenario cell, metric, platform
pair), carrying the paired mean difference, its bootstrap interval over
``truth_id`` blocks, the probability each platform is better, and both
platforms' conditional means *with their denominators*. Practical equivalence is
attached as a labelled column at a stated threshold rather than baked in, because
Analysis 5 sweeps that threshold and the specification requires one identical
rule across analyses.

This is deliberately not an extension of ``scripts/compare_corrected.py``. That
script compares two *models* at fixed factor settings and filters to completed
runs before computing anything; this one compares *factor levels* within one
model and must retain infeasible runs, which are Analysis 4's entire subject.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity import design  # noqa: E402
from sensitivity.core import (  # noqa: E402
    ECOLOGICAL_METRICS,
    HIGHER_IS_BETTER,
    PLATFORM_COL,
    add_context_attributes,
    attach_reference,
    effective_metric,
    feasibility_table,
    load_manifest_results,
    paired_rows,
    probability_best_frame,
)
from sensitivity.qc import (  # noqa: E402
    CheckResult,
    check_no_accidental_pooling,
    check_no_duplicate_platform_rows,
    check_paired_truth_within_groups,
    check_platform_column_is_the_manifest_identity,
    check_swept_parameter_reached_model,
)

RESULTS = REPO / "results" / "platform_sensitivity_v1"
ANALYSIS = REPO / "analysis" / "platform_sensitivity_v1"
DATA = ANALYSIS / "data"

#: The decision tolerance used for the headline classification. Two percentage
#: points on a 0-1 response scale -- a stated convention, not a biological
#: constant. Analysis 5 recomputes every classification across a grid of these.
DEFAULT_EQUIVALENCE = 0.02
EQUIVALENCE_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)

N_BOOT = 2000
BOOTSTRAP_SEED = 20260901


def _classify(differences: pd.Series, threshold: float) -> pd.Series:
    """Practical-equivalence verdict on mean paired differences.

    One rule, used identically everywhere: a contrast is practically equivalent
    when the magnitude of its mean paired difference is at or below `threshold`.
    Threshold 0 is winner-takes-all except for exact ties.
    """
    if threshold <= 0.0:
        return differences.abs() == 0.0
    return differences.abs() <= threshold


def _attach_platform_summaries(
    contrasts: pd.DataFrame,
    frame: pd.DataFrame,
    *,
    cell_columns: Sequence[str],
) -> pd.DataFrame:
    """Add each platform's conditional mean, denominator, feasibility, P(best)."""
    if contrasts.empty:
        return contrasts

    feasibility = feasibility_table(frame, cell_columns=cell_columns)
    best = probability_best_frame(frame, cell_columns=cell_columns)

    out = contrasts
    for side in ("a", "b"):
        platform_key = f"platform_{side}"

        keep = [*cell_columns, PLATFORM_COL, "p_feasible", "n_replications"]
        metric_cols = [c for c in feasibility.columns if c.endswith(("__conditional_mean", "__n"))]
        side_feas = feasibility[[*keep, *metric_cols]].copy()
        out = out.merge(
            side_feas,
            how="left",
            left_on=[*cell_columns, platform_key],
            right_on=[*cell_columns, PLATFORM_COL],
            suffixes=("", f"__{side}drop"),
        ).drop(columns=[PLATFORM_COL])
        out = out.rename(
            columns={
                "p_feasible": f"p_feasible_{side}",
                "n_replications": f"n_replications_{side}",
            }
        )
        # Pick out the mean/denominator for this row's own metric only.
        out[f"mean_{side}"] = [
            row.get(f"{row['metric']}__conditional_mean", np.nan)
            for _, row in out.iterrows()
        ]
        out[f"n_{side}"] = [
            row.get(f"{row['metric']}__n", np.nan) for _, row in out.iterrows()
        ]
        spent = [c for c in out.columns if c.endswith(("__conditional_mean", "__n"))]
        out = out.drop(columns=spent)

        out = out.merge(
            best.rename(columns={"probability_best": f"probability_best_{side}"}),
            how="left",
            left_on=[*cell_columns, "metric", platform_key],
            right_on=[*cell_columns, "metric", PLATFORM_COL],
        ).drop(columns=[PLATFORM_COL])
    return out


def summarize(
    frame: pd.DataFrame,
    *,
    cell_columns: Sequence[str],
    contrasts: Sequence[tuple[str, str]] | None = None,
    metrics: Sequence[str] = ECOLOGICAL_METRICS,
) -> pd.DataFrame:
    """The standard contrast table for one analysis."""
    rows = paired_rows(
        frame,
        cell_columns=cell_columns,
        metrics=metrics,
        contrasts=contrasts,
        n_boot=N_BOOT,
        seed=BOOTSTRAP_SEED,
    )
    if rows.empty:
        return rows
    rows = _attach_platform_summaries(rows, frame, cell_columns=cell_columns)
    rows["equivalence_threshold"] = DEFAULT_EQUIVALENCE
    rows["practically_equivalent"] = _classify(rows["mean_difference"], DEFAULT_EQUIVALENCE)
    rows["preferred_platform"] = np.where(
        rows["practically_equivalent"],
        "equivalent",
        np.where(
            (rows["mean_difference"] > 0) == rows["higher_is_better"],
            rows["platform_a"],
            rows["platform_b"],
        ),
    )
    return add_context_attributes(rows)


def _write(frame: pd.DataFrame, name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO)}  ({len(frame)} rows)")
    return path


# --------------------------------------------------------------------------
# Analysis 1
# --------------------------------------------------------------------------


def _sweep_analysis(
    sweep_manifest: str, sweep_factors: Sequence[str], output_name: str
) -> list[CheckResult]:
    """One Analysis-1 sweep, joined to the nominal reference platforms."""
    sweep = load_manifest_results(RESULTS, sweep_manifest)
    reference = load_manifest_results(RESULTS, "sens_a1_reference")

    # The reference's own copy of the swept platform would duplicate the sweep's
    # nominal level against the same truth, so it is dropped before broadcasting.
    swept_platforms = set(sweep[PLATFORM_COL].unique())
    reference = reference[~reference[PLATFORM_COL].isin(swept_platforms)]

    combined, checks = attach_reference(
        sweep, reference, sweep_factors=list(sweep_factors)
    )
    cell_columns = ["factor_context", "factor_attenuation", *sweep_factors]
    checks.append(check_paired_truth_within_groups(combined))

    # Only contrasts involving the swept platform. The comparators do not vary
    # along this sweep's axes, so a static-versus-UGV contrast would be repeated
    # identically in all 20 or 24 parameter cells -- inflating the table and,
    # worse, letting Analysis 5 count one contrast dozens of times when it
    # tallies ties.
    swept = sorted(swept_platforms)
    comparators = sorted(set(reference[PLATFORM_COL].unique()))
    contrasts = [(platform, other) for platform in swept for other in comparators]

    table = summarize(combined, cell_columns=cell_columns, contrasts=contrasts)
    _write(table, output_name)
    return checks


def analysis1_uav() -> list[CheckResult]:
    checks = _sweep_analysis(
        "sens_a1_uav_noise_dwell",
        ["factor_uav_noise", "factor_uav_dwell"],
        "sensitivity_uav_noise_dwell",
    )
    sweep = load_manifest_results(RESULTS, "sens_a1_uav_noise_dwell")
    checks.append(
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_uav_noise",
            realized_column="realized_self_noise_hover_db",
            expected={
                design.level_name("noise", offset): design.UAV_NOMINAL_NOISE_DB["hover"] + offset
                for offset in design.UAV_NOISE_OFFSETS_DB
            },
        )
    )
    checks.append(
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_uav_dwell",
            realized_column="realized_dwell_s",
            expected={
                design.level_name("dwell", m): design.UAV_NOMINAL_DWELL_S * m
                for m in design.DWELL_MULTIPLIERS
            },
        )
    )
    return checks


def _payload_anchor_check() -> CheckResult:
    """Payload weight 1.0 must reproduce the nominal UGV array exactly.

    The strongest end-to-end check the programme has. The swept UGV at weight 1
    is configured identically to `configs/platforms/ugv_array.yaml`, and it
    observes the same latent truth as the reference `ugv_array` rows, so every
    metric must agree to the bit. If it does not, either the interpolation does
    not land where the parameter map says it does, or the override does not
    reach the observation model, or the truths are not actually shared -- and
    each of those would invalidate the whole payload axis.
    """
    level = design.level_name("payload", 1.0)
    try:
        sweep = load_manifest_results(RESULTS, "sens_a1_ugv_dwell_payload")
        reference = load_manifest_results(RESULTS, "sens_a1_reference")
    except FileNotFoundError as exc:
        return CheckResult("payload weight 1.0 reproduces the nominal array", False, str(exc))

    # Hold dwell at its nominal level too, so the only difference is the sensor.
    nominal_dwell = design.level_name("dwell", 1.0)
    anchor = sweep[
        (sweep["factor_ugv_payload"] == level)
        & (sweep["factor_ugv_dwell"] == nominal_dwell)
    ]
    array = reference[reference[PLATFORM_COL] == "ugv_array"]
    keys = ["truth_id", "factor_context", "factor_attenuation"]
    merged = anchor.merge(array, on=keys, suffixes=("__sweep", "__ref"))
    if merged.empty:
        return CheckResult(
            "payload weight 1.0 reproduces the nominal array", False,
            "no matched rows; check the truth join",
        )

    mismatched = []
    for metric in ECOLOGICAL_METRICS:
        left, right = f"{metric}__sweep", f"{metric}__ref"
        if left not in merged or right not in merged:
            continue
        same = np.isclose(merged[left], merged[right], rtol=0, atol=0, equal_nan=True)
        if not same.all():
            mismatched.append(f"{metric} ({int((~same).sum())}/{len(merged)} rows)")

    return CheckResult(
        "payload weight 1.0 reproduces the nominal array",
        not mismatched,
        (
            f"{len(merged)} matched replications, every metric bit-identical"
            if not mismatched
            else f"differs on {', '.join(mismatched)}"
        ),
        {"n_matched": int(len(merged))},
    )


def analysis1_ugv() -> list[CheckResult]:
    checks = _sweep_analysis(
        "sens_a1_ugv_dwell_payload",
        ["factor_ugv_dwell", "factor_ugv_payload"],
        "sensitivity_ugv_dwell_payload",
    )
    sweep = load_manifest_results(RESULTS, "sens_a1_ugv_dwell_payload")
    checks.append(
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_ugv_dwell",
            realized_column="realized_dwell_s",
            expected={
                design.level_name("dwell", m): design.UGV_NOMINAL_DWELL_S * m
                for m in design.DWELL_MULTIPLIERS
            },
        )
    )
    checks.append(
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_ugv_payload",
            realized_column="realized_sensor_self_noise_db",
            expected={
                design.level_name("payload", w): 20.0 - 6.0 * w
                for w in design.PAYLOAD_WEIGHTS
            },
        )
    )
    checks.append(
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_ugv_payload",
            realized_column="realized_sensor_gain_db_total",
            expected={
                design.level_name("payload", w): (9.0 * w if w > 0 else 0.0) + 2.5 * w
                for w in design.PAYLOAD_WEIGHTS
            },
        )
    )
    checks.append(_payload_anchor_check())
    return checks


#: Contexts whose budget imposes no realized cap, so a requested effort is the
#: effort actually deployed.
_UNCAPPED_CONTEXTS = [
    name
    for name, attrs in design.CONTEXT_ATTRIBUTES.items()
    if attrs["budget"] == "equal_calendar_time"
]


def analysis1_static() -> list[CheckResult]:
    checks = _sweep_analysis(
        "sens_a1_static_effort", ["factor_static_effort"], "sensitivity_static_effort"
    )
    sweep = load_manifest_results(RESULTS, "sens_a1_static_effort")

    # The parameter-reach check is scoped to the uncapped contexts on purpose.
    # Under `equal_total_cost` or `equal_human_labor` the effort scan reduces a
    # requested station count until the survey fits the cap -- 16 becomes 13, 9
    # or 6 in this grid -- so requiring the request to equal the realized count
    # everywhere would report the budget working correctly as a failure. What
    # the capped contexts have to satisfy is the weaker, and correct, property
    # that the realized count never exceeds the request.
    uncapped = sweep[sweep["factor_context"].isin(_UNCAPPED_CONTEXTS)]
    checks.append(
        check_swept_parameter_reached_model(
            uncapped,
            factor_column="factor_static_effort",
            realized_column="realized_n_stations",
            expected={
                design.level_name("effort", m): round(design.STATIC_NOMINAL_STATIONS * m)
                for m in design.STATIC_EFFORT_MULTIPLIERS
            },
        )
    )

    requested = sweep["factor_static_effort"].map(
        {
            design.level_name("effort", m): round(design.STATIC_NOMINAL_STATIONS * m)
            for m in design.STATIC_EFFORT_MULTIPLIERS
        }
    )
    over = int((sweep["realized_n_stations"] > requested).sum())
    checks.append(
        CheckResult(
            "capped budgets never deploy more stations than requested",
            over == 0,
            f"{len(sweep)} rows checked, {over} deploying more than the request",
            {"n_rows": int(len(sweep)), "n_over": over},
        )
    )
    return checks


def analysis1_static_random() -> list[CheckResult]:
    """The static-effort ladder again, under random rather than grid placement.

    Grid placement makes count and geometry a single factor, and measurably so
    (see the manifest header). This arm holds the ladder fixed and randomizes
    placement, so the two together separate "more stations" from "a
    differently-shaped array".
    """
    checks = _sweep_analysis(
        "sens_a1_static_effort_random",
        ["factor_static_effort_random"],
        "sensitivity_static_effort_random",
    )
    sweep = load_manifest_results(RESULTS, "sens_a1_static_effort_random")
    uncapped = sweep[sweep["factor_context"].isin(_UNCAPPED_CONTEXTS)]
    checks.append(
        check_swept_parameter_reached_model(
            uncapped,
            factor_column="factor_static_effort_random",
            realized_column="realized_n_stations",
            expected={
                design.level_name("effort", m): round(design.STATIC_NOMINAL_STATIONS * m)
                for m in design.STATIC_EFFORT_MULTIPLIERS
            },
        )
    )
    return checks


# --------------------------------------------------------------------------
# Analysis 2
# --------------------------------------------------------------------------


def analysis2_attrition(durations: Sequence[str] = ("d1", "d7", "d30")) -> list[CheckResult]:
    """Static-vs-mobile crossovers as a function of daily station attrition."""
    frames: list[pd.DataFrame] = []
    checks: list[CheckResult] = []

    for duration in durations:
        try:
            reference = load_manifest_results(RESULTS, f"sens_a2_reference_{duration}")
            screening = load_manifest_results(RESULTS, f"sens_a2_attrition_{duration}")
        except FileNotFoundError as exc:
            checks.append(CheckResult(f"attrition {duration} present", False, str(exc)))
            continue
        # The adaptive-refinement levels are the same experiment at a finer
        # attrition grid, so they concatenate rather than forming a new family.
        try:
            refined = load_manifest_results(RESULTS, f"sens_a2_refine_{duration}")
            sweep = pd.concat([screening, refined], ignore_index=True, sort=False)
        except FileNotFoundError:
            checks.append(
                CheckResult(
                    f"attrition {duration} refinement present", False,
                    f"sens_a2_refine_{duration} has not been run; crossover brackets "
                    "will be wider than the specification's 0.025",
                )
            )
            sweep = screening

        combined, family_checks = attach_reference(
            sweep, reference, sweep_factors=["factor_attrition"]
        )
        checks.extend(family_checks)
        checks.append(check_paired_truth_within_groups(combined))
        frames.append(combined)

    if not frames:
        return checks

    combined = pd.concat(frames, ignore_index=True, sort=False)
    cell_columns = [
        "factor_duration", "factor_context", "factor_attenuation", "factor_attrition"
    ]
    table = summarize(combined, cell_columns=cell_columns)

    # The attrition probability as a number, so a crossover can be located on a
    # continuous axis rather than between two level names.
    rates = {
        design.level_name("a", p): p for p in design.ALL_ATTRITION_PROBABILITIES
    }
    table["attrition_rate_per_day"] = table["factor_attrition"].map(rates)
    table = table.sort_values(
        [*[c for c in cell_columns if c != "factor_attrition"], "metric",
         "platform_a", "platform_b", "attrition_rate_per_day"]
    )
    table = _annotate_crossovers(table, cell_columns=cell_columns)
    _write(table, "attrition_threshold")

    crossings = table[table["sign_change_to_next"].astype(bool)]
    widest = float(crossings["crossover_bracket_width"].max()) if len(crossings) else 0.0
    checks.append(
        CheckResult(
            "every Static-UGV crossover is bracketed to 0.025 or finer",
            widest <= 0.025 + 1e-9,
            f"{len(crossings)} sign changes located, widest bracket {widest:.3f}",
            {"n_crossings": int(len(crossings)), "widest_bracket": widest},
        )
    )
    return checks


def _annotate_crossovers(table: pd.DataFrame, *, cell_columns: Sequence[str]) -> pd.DataFrame:
    """Mark where a contrast's mean paired difference changes sign.

    Annotated on the row *below* the change, so the crossover is bracketed by
    (this row's rate, the next row's rate). The specification asks for the
    interval containing the crossover, not a point estimate the grid cannot
    support; `crossover_bracket_width` is what the adaptive refinement step
    drives below 0.025.

    The probability-based thresholds the specification also asks for --
    P(UGV best) above 0.5 and 0.8 -- are read from the `probability_best_*`
    columns already on every row, and are not recomputed here.
    """
    group_columns = [c for c in cell_columns if c != "factor_attrition"] + [
        "metric", "platform_a", "platform_b"
    ]
    table = table.copy()
    table["sign_change_to_next"] = False
    table["next_attrition_rate"] = np.nan

    for _, group in table.groupby(group_columns, dropna=False):
        ordered = group.sort_values("attrition_rate_per_day")
        differences = ordered["mean_difference"].to_numpy()
        rates = ordered["attrition_rate_per_day"].to_numpy()
        for i in range(len(ordered) - 1):
            if np.isfinite(differences[i]) and np.isfinite(differences[i + 1]):
                if np.sign(differences[i]) != np.sign(differences[i + 1]):
                    table.loc[ordered.index[i], "sign_change_to_next"] = True
                    table.loc[ordered.index[i], "next_attrition_rate"] = rates[i + 1]
    table["crossover_bracket_width"] = (
        table["next_attrition_rate"] - table["attrition_rate_per_day"]
    )

    # The specification asks for three further thresholds alongside the sign
    # change: where the difference enters the practical-equivalence region, and
    # where the probability that the mobile platform is best crosses 0.5 and
    # 0.8. Each is reported as the interval the grid resolves, not as a point.
    for column in (
        "enters_equivalence_to_next",
        "p_best_b_crosses_50_to_next",
        "p_best_b_crosses_80_to_next",
    ):
        table[column] = False

    for _, group in table.groupby(group_columns, dropna=False):
        ordered = group.sort_values("attrition_rate_per_day")
        threshold = float(ordered["equivalence_threshold"].iloc[0])
        equivalent = ordered["mean_difference"].abs().to_numpy() <= threshold
        probability = ordered.get("probability_best_b")
        probability = (
            probability.to_numpy() if probability is not None else np.full(len(ordered), np.nan)
        )
        for i in range(len(ordered) - 1):
            if not equivalent[i] and equivalent[i + 1]:
                table.loc[ordered.index[i], "enters_equivalence_to_next"] = True
            for level, column in ((0.5, "p_best_b_crosses_50_to_next"),
                                  (0.8, "p_best_b_crosses_80_to_next")):
                if (
                    np.isfinite(probability[i])
                    and np.isfinite(probability[i + 1])
                    and probability[i] < level <= probability[i + 1]
                ):
                    table.loc[ordered.index[i], column] = True
    return table


# --------------------------------------------------------------------------
# Analysis 3
# --------------------------------------------------------------------------


def analysis3_propagation() -> list[CheckResult]:
    frame = load_manifest_results(RESULTS, "sens_a3_propagation")
    checks = [
        check_paired_truth_within_groups(frame),
        check_no_duplicate_platform_rows(
            frame, extra_keys=["factor_propagation", "factor_ambient"]
        ),
        check_platform_column_is_the_manifest_identity(frame),
    ]
    cell_columns = ["factor_context", "factor_ambient", "factor_propagation"]
    # Absolute detections are a required outcome here: attenuation obviously
    # lowers detection counts, and the scientific question is whether it also
    # reorders platforms, so both have to be visible in the same table.
    table = summarize(
        frame, cell_columns=cell_columns, metrics=[*ECOLOGICAL_METRICS, "n_detections"]
    )

    magnitudes: dict[str, float] = {"veg0_shared": 0.0}
    formulations: dict[str, str] = {"veg0_shared": "identical at zero"}
    for path_name in design.PATH_MODELS:
        for veg in design.PROPAGATION_MAGNITUDES:
            if veg == 0.0:
                continue
            level = design.level_name(f"{path_name}_veg", veg)
            magnitudes[level] = veg
            formulations[level] = path_name
    table["veg_attenuation_db_per_m"] = table["factor_propagation"].map(magnitudes)
    table["path_formulation"] = table["factor_propagation"].map(formulations)
    _write(table, "propagation_magnitude")
    checks.append(
        check_no_accidental_pooling(
            table,
            cell_columns=cell_columns,
            expected_cells=len(design.CTX_PROP4)
            * len(design.AMBIENT_NOISE_LEVELS)
            * len(design.PROPAGATION_LEVELS),
        )
    )
    return checks


# --------------------------------------------------------------------------
# Analysis 4
# --------------------------------------------------------------------------


def analysis4_feasibility() -> list[CheckResult]:
    """Two-part feasibility reporting, and the effective-metric convention."""
    #: Scenario factors that both feasibility sources carry. `source` keeps the
    #: two apart, because infeasibility must never be pooled across experiments
    #: with different scenario definitions.
    context_columns = ["factor_context", "factor_attenuation"]
    frames = []
    for name, key in (
        ("sens_a1_reference", "a1_reference"),
        ("sens_a4_feasibility_stress", "a4_stress"),
    ):
        try:
            frame = load_manifest_results(RESULTS, name)
        except FileNotFoundError:
            continue
        frame["source"] = key
        frames.append(frame)
    if not frames:
        return [CheckResult("feasibility inputs present", False, "no source manifests found")]

    combined = pd.concat(frames, ignore_index=True, sort=False)
    cell_columns = ["source", *context_columns]

    two_part = feasibility_table(combined, cell_columns=cell_columns)
    two_part = add_context_attributes(two_part)
    _write(two_part, "feasibility_two_part")

    # The effective metrics are a decision convention, computed per row and then
    # summarized, and labelled as such wherever they appear.
    effective = combined.copy()
    for metric in ECOLOGICAL_METRICS:
        if metric in effective.columns:
            effective[metric] = effective_metric(
                effective, metric, higher_is_better=HIGHER_IS_BETTER[metric]
            )
    # Every row now carries a defined value, so all rows count -- that is the
    # point of the convention.
    effective["status"] = "completed"
    adjusted = summarize(effective, cell_columns=cell_columns)
    adjusted["metric_convention"] = "feasibility_adjusted (infeasible = no information)"
    _write(adjusted, "feasibility_adjusted")

    return [
        CheckResult(
            "infeasible runs retained in the feasibility denominator",
            bool((two_part["n_infeasible"] > 0).any()),
            f"{int(two_part['n_infeasible'].sum())} infeasible replications across "
            f"{len(two_part)} platform-cells",
        )
    ]


# --------------------------------------------------------------------------
# Analysis 5
# --------------------------------------------------------------------------


def analysis5_equivalence(table_names: Sequence[str]) -> list[CheckResult]:
    """Reclassify every paired contrast across the equivalence-threshold grid."""
    frames = []
    for name in table_names:
        path = DATA / f"{name}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["analysis_table"] = name
        frames.append(frame)
    if not frames:
        return [CheckResult("equivalence inputs present", False, "no analysis tables found")]

    contrasts = pd.concat(frames, ignore_index=True, sort=False)
    contrasts = contrasts[np.isfinite(contrasts["mean_difference"])]

    rows = []
    for threshold in EQUIVALENCE_GRID:
        equivalent = _classify(contrasts["mean_difference"], threshold)
        winner = np.where(
            equivalent,
            "equivalent",
            np.where(
                (contrasts["mean_difference"] > 0) == contrasts["higher_is_better"],
                contrasts["platform_a"],
                contrasts["platform_b"],
            ),
        )
        assigned = pd.Series(winner, index=contrasts.index)
        for (table_name, metric), group in contrasts.assign(winner=assigned).groupby(
            ["analysis_table", "metric"]
        ):
            counts = group["winner"].value_counts()
            rows.append(
                {
                    "equivalence_threshold": threshold,
                    "analysis_table": table_name,
                    "metric": metric,
                    "n_contrasts": int(len(group)),
                    "n_equivalent": int(counts.get("equivalent", 0)),
                    "proportion_equivalent": float(
                        counts.get("equivalent", 0) / len(group)
                    ),
                    **{
                        f"wins_{platform}": int(counts.get(platform, 0))
                        for platform in design.PLATFORM_LABELS
                    },
                }
            )
    summary = pd.DataFrame(rows)

    # Transitions from platform-preferred to equivalent as the threshold widens.
    # The winner counts above say how many contrasts each platform holds at a
    # given threshold; this says which platform *lost* them, which is what
    # decides whether widening the tolerance is neutral between platforms.
    verdict_at = {
        threshold: pd.Series(
            np.where(
                _classify(contrasts["mean_difference"], threshold),
                "equivalent",
                np.where(
                    (contrasts["mean_difference"] > 0) == contrasts["higher_is_better"],
                    contrasts["platform_a"],
                    contrasts["platform_b"],
                ),
            ),
            index=contrasts.index,
        )
        for threshold in EQUIVALENCE_GRID
    }
    transitions = []
    for lower, upper in zip(EQUIVALENCE_GRID, EQUIVALENCE_GRID[1:], strict=False):
        became_tie = (verdict_at[lower] != "equivalent") & (verdict_at[upper] == "equivalent")
        for (table_name, metric), group in contrasts.assign(
            _from=verdict_at[lower], _tie=became_tie
        ).groupby(["analysis_table", "metric"]):
            lost = group.loc[group["_tie"], "_from"].value_counts()
            transitions.append(
                {
                    "threshold_from": lower,
                    "threshold_to": upper,
                    "analysis_table": table_name,
                    "metric": metric,
                    "n_became_equivalent": int(group["_tie"].sum()),
                    **{
                        f"lost_by_{platform}": int(lost.get(platform, 0))
                        for platform in design.PLATFORM_LABELS
                    },
                }
            )
    _write(pd.DataFrame(transitions), "equivalence_transitions")

    _write(summary, "equivalence_threshold")

    effects = contrasts[
        ["analysis_table", "metric", "platform_a", "platform_b", "mean_difference"]
    ].copy()
    effects["absolute_difference"] = effects["mean_difference"].abs()
    _write(effects, "effect_size_distribution")

    # Stability: does a contrast keep its verdict across the whole grid?
    verdicts = pd.DataFrame(
        {
            f"threshold_{threshold:g}": np.where(
                _classify(contrasts["mean_difference"], threshold),
                "equivalent",
                np.where(
                    (contrasts["mean_difference"] > 0) == contrasts["higher_is_better"],
                    contrasts["platform_a"],
                    contrasts["platform_b"],
                ),
            )
            for threshold in EQUIVALENCE_GRID
        }
    )
    stability = contrasts[["analysis_table", "metric", "platform_a", "platform_b"]].copy()
    stability = pd.concat([stability.reset_index(drop=True), verdicts], axis=1)
    threshold_columns = [c for c in stability.columns if c.startswith("threshold_")]
    stability["stable_across_grid"] = stability[threshold_columns].nunique(axis=1) == 1
    _write(stability, "preference_stability")

    return [
        CheckResult(
            "equivalence threshold is an explicit parameter",
            True,
            f"{len(EQUIVALENCE_GRID)} thresholds applied to {len(contrasts)} contrasts",
        )
    ]


# --------------------------------------------------------------------------


BUILDERS = {
    "uav_noise_dwell": analysis1_uav,
    "ugv_dwell_payload": analysis1_ugv,
    "static_effort": analysis1_static,
    "static_effort_random": analysis1_static_random,
    "attrition": analysis2_attrition,
    "propagation": analysis3_propagation,
    "feasibility": analysis4_feasibility,
}

#: Tables Analysis 5 reclassifies. Order fixed for reproducibility.
EQUIVALENCE_SOURCES = [
    "sensitivity_uav_noise_dwell",
    "sensitivity_ugv_dwell_payload",
    "sensitivity_static_effort",
    "sensitivity_static_effort_random",
    "attrition_threshold",
    "propagation_magnitude",
]


def write_quality_control(checks: list[CheckResult]) -> None:
    lines = [
        "# Quality control — platform-sensitivity program",
        "",
        "Generated by `scripts/analyze_sensitivity.py`. Every check below runs",
        "against the realized replication tables, not against the manifests.",
        "Pre-flight manifest checks are separate:",
        "`python scripts/validate_sensitivity_manifests.py`.",
        "",
        f"**{sum(c.passed for c in checks)} of {len(checks)} checks passed.**",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for check in checks:
        detail = check.detail.replace("|", "\\|")
        lines.append(f"| {check.name} | {'PASS' if check.passed else 'FAIL'} | {detail} |")
    lines.append("")
    (ANALYSIS / "quality_control.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {(ANALYSIS / 'quality_control.md').relative_to(REPO)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None, choices=list(BUILDERS))
    args = parser.parse_args()

    selected = args.only or list(BUILDERS)
    checks: list[CheckResult] = []

    for name in selected:
        print(f"{name}:")
        try:
            checks.extend(BUILDERS[name]())
        except FileNotFoundError as exc:
            print(f"  skipped: {exc}")
            checks.append(CheckResult(f"{name} inputs present", False, str(exc)))

    print("equivalence:")
    checks.extend(analysis5_equivalence(EQUIVALENCE_SOURCES))

    write_quality_control(checks)
    failed = [c for c in checks if not c.passed]
    if failed:
        print(f"\n{len(failed)} quality-control check(s) failed:")
        for check in failed:
            print(f"  - {check}")
    else:
        print(f"\nall {len(checks)} quality-control checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

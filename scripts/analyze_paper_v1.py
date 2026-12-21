"""Build the paper_v1 analysis tables and quality control.

    python scripts/analyze_paper_v1.py
    python scripts/analyze_paper_v1.py --only b d

Reads ``results/paper_v1`` and writes ``analysis/paper_v1/data/*.csv`` plus
``analysis/paper_v1/quality_control.md``. Writes nothing under ``results/``.

Every table is built from ``replication_metrics.parquet`` filtered to
``status == "completed"``, never from ``aggregated_metrics.parquet``. The
aggregated table pools infeasible replications into its means, and an
infeasible run records ``false_absence_rate = 0.0`` -- a *perfect* score on a
lower-is-better metric -- so a mean read from it is contaminated in the
direction that flatters whichever platform failed most often.

The pairing, bootstrap, feasibility and quality-control machinery is the
sensitivity programme's, unchanged (``scripts/sensitivity/{core,qc}.py``); only
this programme's table builders are new.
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

from paper import design  # noqa: E402
from paper.attrition import attrition_table  # noqa: E402
from sensitivity.core import (  # noqa: E402
    COMPLETED,
    ECOLOGICAL_METRICS,
    HIGHER_IS_BETTER,
    PLATFORM_COL,
    attach_reference,
    classify_equivalent,
    contrast_table,
    effective_metric,
    feasibility_table,
    load_manifest_results,
)
from sensitivity.qc import (  # noqa: E402
    CheckResult,
    check_denominators_present,
    check_every_varied_factor_is_a_cell_column,
    check_failures_are_not_infeasibility,
    check_no_accidental_pooling,
    check_no_duplicate_platform_rows,
    check_paired_truth_within_groups,
    check_platform_column_is_the_manifest_identity,
    check_swept_categorical_reached_model,
    check_swept_parameter_is_monotonic,
    check_swept_parameter_reached_model,
    check_ugv_array_distinct_from_ugv,
)

RESULTS = REPO / "results" / "paper_v1"
ANALYSIS = REPO / "analysis" / "paper_v1"
DATA = ANALYSIS / "data"

DEFAULT_EQUIVALENCE = 0.02
EQUIVALENCE_GRID = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05)
N_BOOT = 2000
BOOTSTRAP_SEED = design.CORE_SEED

ATTENUATION_VALUES = {"none": 0.0, "moderate": 0.02, "dense": 0.05}
DURATION_DAYS = {"d1": 1, "d7": 7, "d30": 30}
WAYPOINT_MULTIPLIER = {"wx1": 1, "wx2": 2, "wx4": 4}
MAST_HEIGHT_M = {"mast2": 2.0, "mast5": 5.0, "mast10": 10.0}
STATIC_MICROPHONES = {"n1": 1, "n2_phys": 2, "n2_opti": 2, "n4_phys": 4, "n4_opti": 4}
STATIC_ARRAY_GAIN_DB = {"n1": 0.0, "n2_phys": 3.01, "n2_opti": 4.5, "n4_phys": 6.02, "n4_opti": 9.0}
STATIC_SELF_NOISE_DB = {"nominal": 20.0, "matched": 14.0}


def _write(frame: pd.DataFrame, name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO)}  ({len(frame)} rows)")
    return path


def summarize(
    frame: pd.DataFrame,
    *,
    cell_columns: Sequence[str],
    contrasts: Sequence[tuple[str, str]] | None = None,
    metrics: Sequence[str] = ECOLOGICAL_METRICS,
) -> pd.DataFrame:
    """This programme's binding of the shared contrast builder."""
    rows = contrast_table(
        frame,
        cell_columns=cell_columns,
        contrasts=contrasts,
        metrics=metrics,
        equivalence_threshold=DEFAULT_EQUIVALENCE,
        n_boot=N_BOOT,
        seed=BOOTSTRAP_SEED,
    )
    if rows.empty:
        return rows
    for column, mapping in (
        ("factor_attenuation", ATTENUATION_VALUES),
        ("factor_duration", DURATION_DAYS),
        ("factor_ugv_waypoints", WAYPOINT_MULTIPLIER),
        ("factor_ugv_mast", MAST_HEIGHT_M),
        ("factor_static_array", STATIC_MICROPHONES),
        ("factor_static_mic_quality", STATIC_SELF_NOISE_DB),
    ):
        if column in rows.columns:
            target = {
                "factor_attenuation": "veg_attenuation_db_per_m",
                "factor_duration": "survey_days",
                "factor_ugv_waypoints": "waypoint_multiplier",
                "factor_ugv_mast": "mast_height_m",
                "factor_static_array": "static_microphones",
                "factor_static_mic_quality": "static_self_noise_db",
            }[column]
            rows[target] = rows[column].map(mapping)
    if "factor_static_array" in rows.columns:
        rows["static_array_gain_db"] = rows["factor_static_array"].map(STATIC_ARRAY_GAIN_DB)
    return rows


def _saturation(frame: pd.DataFrame, *, cell_columns: Sequence[str]) -> pd.DataFrame:
    """At-bound share per metric and platform: how censored is each response?"""
    done = frame[frame["status"] == COMPLETED]
    rows = []
    for metric in ECOLOGICAL_METRICS:
        values = pd.to_numeric(done[metric], errors="coerce")
        grouped = done.assign(_v=values).groupby([*cell_columns, PLATFORM_COL])["_v"]
        for key, series in grouped:
            rows.append(
                {
                    **dict(zip([*cell_columns, PLATFORM_COL], key, strict=True)),
                    "metric": metric,
                    "n": int(series.notna().sum()),
                    "mean": float(series.mean()),
                    "share_at_one": float((series == 1.0).mean()),
                    "share_at_zero": float((series == 0.0).mean()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# B: the core comparison
# --------------------------------------------------------------------------


def analysis_b() -> list[CheckResult]:
    frame = load_manifest_results(RESULTS, "paper_b_comparison")
    cell_columns = ["factor_context", "factor_attenuation", "factor_duration"]
    checks = [
        check_paired_truth_within_groups(frame),
        check_platform_column_is_the_manifest_identity(frame),
        check_ugv_array_distinct_from_ugv(frame),
        check_swept_parameter_reached_model(
            frame,
            factor_column="factor_attenuation",
            realized_column="realized_veg_attenuation_db_per_m",
            expected=ATTENUATION_VALUES,
        ),
        check_every_varied_factor_is_a_cell_column(
            frame, cell_columns=cell_columns, ignore=["factor_disturbance"]
        ),
    ]
    table = summarize(frame, cell_columns=cell_columns)
    _write(table, "core_comparison")
    _write(_saturation(frame, cell_columns=cell_columns), "metric_saturation")
    checks += [
        check_no_accidental_pooling(
            table,
            cell_columns=cell_columns,
            expected_cells=len(design.CTX_A9) * len(ATTENUATION_VALUES) * len(DURATION_DAYS),
        ),
        check_denominators_present(table, mean_columns=["mean_a", "mean_b"]),
    ]
    return checks


# --------------------------------------------------------------------------
# C: the static microphone ladder
# --------------------------------------------------------------------------


def analysis_c() -> list[CheckResult]:
    sweep = load_manifest_results(RESULTS, "paper_c_static_mics")
    array_ref = load_manifest_results(RESULTS, "paper_c_reference")
    mobile_ref = load_manifest_results(RESULTS, "paper_c_mobile_reference")

    # The UGV-array reference keys its arms on `factor_ugv_array_gain`, not on
    # the platform factor, so it carries no `factor_platform` at all. Relabelled
    # here for two reasons: concatenating it with the mobile reference would
    # otherwise leave NaN in the platform column, and -- worse -- if both gain
    # models did land in that column as `ugv_array` they would be averaged
    # together, destroying the physical-versus-optimistic contrast this
    # programme exists to draw.
    array_ref = array_ref.copy()
    array_ref[PLATFORM_COL] = array_ref["factor_ugv_array_gain"]
    reference = pd.concat([array_ref, mobile_ref], ignore_index=True, sort=False)

    checks = [
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_static_array",
            realized_column="realized_sensor_array_size",
            expected={k: float(v) for k, v in STATIC_MICROPHONES.items()},
        ),
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_static_mic_quality",
            realized_column="realized_sensor_self_noise_db",
            expected=STATIC_SELF_NOISE_DB,
        ),
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_static_array",
            realized_column="realized_sensor_array_gain_db",
            expected=STATIC_ARRAY_GAIN_DB,
        ),
    ]
    combined, family = attach_reference(
        sweep, reference, sweep_factors=["factor_static_array", "factor_static_mic_quality"]
    )
    checks += family
    checks.append(check_paired_truth_within_groups(combined))
    checks.append(
        check_no_duplicate_platform_rows(
            combined,
            extra_keys=[
                "factor_static_array",
                "factor_static_mic_quality",
                "factor_context",
                "factor_attenuation",
                "factor_duration",
            ],
        )
    )

    cell_columns = [
        "factor_context",
        "factor_attenuation",
        "factor_duration",
        "factor_static_array",
        "factor_static_mic_quality",
    ]
    # Restrict to contrasts involving a swept static arm. Without this the
    # comparator-versus-comparator pairs (UAV vs UGV, and the two array gain
    # models against each other) are counted once per rung of a ladder they do
    # not sit on, which would let the equivalence tally double-count them.
    swept = sorted(sweep[PLATFORM_COL].unique())
    comparators = sorted(reference[PLATFORM_COL].unique())
    table = summarize(
        combined,
        cell_columns=cell_columns,
        contrasts=[(a, b) for a in swept for b in comparators],
    )
    _write(table, "microphone_ladder")
    _write(_crossovers(table), "microphone_crossovers")
    checks.append(check_denominators_present(table, mean_columns=["mean_a", "mean_b"]))
    return checks


def _crossovers(table: pd.DataFrame) -> pd.DataFrame:
    """The smallest microphone count at which Static reaches the UGV array.

    Reported as an interval over the measured ladder, with "not reached at 4"
    kept distinct from "reached at 4": the first is a statement about the range
    tested, the second a located crossing. Requires the whole bootstrap
    interval inside the equivalence band, not merely the point estimate, so a
    wide interval straddling the band does not count as having arrived.
    """
    arrays = table[table["platform_b"].str.startswith("ugv_array", na=False)]
    if arrays.empty:
        return pd.DataFrame()
    group = [
        "factor_context",
        "factor_attenuation",
        "factor_duration",
        "factor_static_mic_quality",
        "platform_b",
        "metric",
    ]
    rows = []
    for key, cell in arrays.groupby(group, dropna=False):
        ordered = cell.sort_values("static_microphones")
        inside = ordered["ci_low"].abs().le(DEFAULT_EQUIVALENCE) & ordered["ci_high"].abs().le(
            DEFAULT_EQUIVALENCE
        )
        reached = ordered.loc[inside, "static_microphones"]
        static_wins = ordered[ordered["preferred_platform"] == "static"]["static_microphones"]
        rows.append(
            {
                **dict(zip(group, key, strict=True)),
                "equivalent_from_microphones": int(reached.min()) if len(reached) else np.nan,
                "static_preferred_from_microphones": (
                    int(static_wins.min()) if len(static_wins) else np.nan
                ),
                "reached_within_ladder": bool(len(reached)),
                "max_microphones_tested": int(ordered["static_microphones"].max()),
                "difference_at_1": float(
                    ordered.loc[ordered["static_microphones"] == 1, "mean_difference"].mean()
                ),
                "difference_at_max": float(
                    ordered.loc[
                        ordered["static_microphones"] == ordered["static_microphones"].max(),
                        "mean_difference",
                    ].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# D: the UGV opportunity search
# --------------------------------------------------------------------------

_ALLOCATION_COLUMNS = [
    "waypoints_planned",
    "waypoints_visited",
    "n_passes",
    "n_sorties",
    "distance_m",
    "travel_time_s",
    "nominal_recording_time_s",
]


def analysis_d() -> list[CheckResult]:
    sweep = load_manifest_results(RESULTS, "paper_d_ugv_opportunity")
    reference = load_manifest_results(RESULTS, "paper_d_reference")
    cell_columns = [
        "factor_community_vertical",
        "factor_backdrop",
        "factor_duration",
        "factor_ugv_waypoints",
        "factor_ugv_mast",
        "factor_ugv_policy",
    ]
    checks = [
        check_paired_truth_within_groups(sweep),
        check_swept_parameter_reached_model(
            sweep,
            factor_column="factor_ugv_mast",
            realized_column="realized_mast_height_m",
            expected=MAST_HEIGHT_M,
        ),
        check_swept_categorical_reached_model(
            sweep,
            factor_column="factor_ugv_policy",
            realized_column="policy",
            expected={p: p for p in design.UGV_POLICY_LEVELS},
        ),
        check_swept_parameter_is_monotonic(
            sweep,
            factor_column="factor_ugv_waypoints",
            realized_column="waypoints_planned",
            order=list(design.UGV_WAYPOINT_LEVELS),
        ),
    ]

    # Realized routing, the spatial-versus-temporal evidence.
    done = sweep[sweep["status"] == COMPLETED].copy()
    done["sites_x_passes"] = done["waypoints_visited"] * done["n_passes"]
    coverage = done.groupby(cell_columns)[[*_ALLOCATION_COLUMNS, "sites_x_passes"]].agg(
        ["mean", "count"]
    )
    coverage.columns = [f"{a}_{b}" for a, b in coverage.columns]
    coverage = coverage.reset_index()
    coverage["waypoint_multiplier"] = coverage["factor_ugv_waypoints"].map(WAYPOINT_MULTIPLIER)
    coverage["p_feasible"] = (
        (done.groupby(cell_columns).size() / sweep.groupby(cell_columns).size())
        .reindex(pd.MultiIndex.from_frame(coverage[cell_columns]))
        .to_numpy()
    )
    _write(coverage, "ugv_realized_coverage")

    combined, family = attach_reference(
        sweep,
        reference,
        sweep_factors=["factor_ugv_waypoints", "factor_ugv_mast", "factor_ugv_policy"],
    )
    checks += family
    table = summarize(combined, cell_columns=cell_columns)
    _write(table, "ugv_allocation")
    checks.append(
        check_no_accidental_pooling(
            table,
            cell_columns=cell_columns,
            expected_cells=3 * 3 * 3 * 3 * 2 * 2,
        )
    )

    # Route policy and mast height only on balanced complete cells: a code
    # gate, so an unbalanced comparison cannot be reported by accident.
    for axis, levels, name in (
        ("factor_ugv_policy", design.UGV_POLICY_LEVELS, "ugv_route_policy_balanced"),
        ("factor_ugv_mast", MAST_HEIGHT_M, "ugv_mast_balanced"),
    ):
        others = [c for c in cell_columns if c != axis]
        counts = table.groupby([*others, "metric", "platform_a", "platform_b"])[axis].nunique()
        balanced_keys = counts[counts == len(levels)].index
        balanced = table.set_index([*others, "metric", "platform_a", "platform_b"])
        subset = balanced.loc[balanced.index.isin(balanced_keys)].reset_index()
        _write(subset, name)
        checks.append(
            CheckResult(
                f"{axis} analysed only on balanced cells",
                len(subset) > 0,
                f"{len(subset)} of {len(table)} rows retained "
                f"({len(balanced_keys)} groups with all {len(levels)} levels)",
            )
        )
    return checks


# --------------------------------------------------------------------------
# Attrition thresholds
# --------------------------------------------------------------------------


def analysis_attrition() -> list[CheckResult]:
    table, checks = attrition_table()
    if table.empty:
        return checks
    _write(table, "attrition_threshold")

    static_ugv = table[(table["platform_a"] == "static") & (table["platform_b"] == "ugv")]
    crossings = static_ugv[static_ugv["sign_change_to_next"].astype(bool)]
    widest = float(crossings["crossover_bracket_width"].max()) if len(crossings) else float("nan")

    summary = []
    for key, cell in static_ugv.groupby(["factor_duration", "factor_context", "metric"]):
        ordered = cell.sort_values("attrition_rate_per_day")
        sign = ordered[ordered["sign_change_to_next"].astype(bool)]
        equiv = ordered[ordered["enters_equivalence_to_next"].astype(bool)]
        p50 = ordered[ordered["p_best_b_crosses_50_to_next"].astype(bool)]
        p80 = ordered[ordered["p_best_b_crosses_80_to_next"].astype(bool)]
        summary.append(
            {
                "factor_duration": key[0],
                "factor_context": key[1],
                "metric": key[2],
                "sign_change_low": float(sign["attrition_rate_per_day"].min())
                if len(sign)
                else np.nan,
                "sign_change_high": float(sign["next_attrition_rate"].min())
                if len(sign)
                else np.nan,
                "enters_equivalence_at": float(equiv["attrition_rate_per_day"].min())
                if len(equiv)
                else np.nan,
                "p_ugv_better_exceeds_50_at": float(p50["attrition_rate_per_day"].min())
                if len(p50)
                else np.nan,
                "p_ugv_better_exceeds_80_at": float(p80["attrition_rate_per_day"].min())
                if len(p80)
                else np.nan,
                "n_levels": int(len(ordered)),
            }
        )
    _write(pd.DataFrame(summary), "attrition_thresholds_summary")

    if len(crossings) == 0:
        checks.append(
            CheckResult(
                "Static-UGV crossovers are located or absent",
                True,
                "no sign change anywhere in the tested range -- an absence, not a "
                "narrow bracket, and reported as such",
            )
        )
    else:
        checks.append(
            CheckResult(
                "every Static-UGV crossover is bracketed to 0.025 or finer",
                widest <= 0.025 + 1e-9,
                f"{len(crossings)} sign changes located, widest bracket {widest:.4g}",
                {"n_crossings": int(len(crossings)), "widest_bracket": widest},
            )
        )
    return checks


# --------------------------------------------------------------------------
# Feasibility
# --------------------------------------------------------------------------


def analysis_feasibility() -> list[CheckResult]:
    frames = []
    for name, source in (
        ("paper_b_comparison", "core"),
        ("paper_e_feasibility_stress", "stress"),
    ):
        try:
            frame = load_manifest_results(RESULTS, name)
        except FileNotFoundError:
            continue
        frame["source"] = source
        frames.append(frame)
    if not frames:
        return [CheckResult("feasibility inputs present", False, "no source manifests")]

    combined = pd.concat(frames, ignore_index=True, sort=False)
    cell_columns = ["source", "factor_context", "factor_duration"]
    checks = [
        check_failures_are_not_infeasibility(combined, None),
        check_ugv_array_distinct_from_ugv(combined),
    ]

    two_part = feasibility_table(combined, cell_columns=cell_columns)
    _write(two_part, "feasibility_two_part")

    conditional = summarize(combined, cell_columns=cell_columns)
    _write(conditional, "feasibility_conditional")

    adjusted_frame = combined.copy()
    for metric in ECOLOGICAL_METRICS:
        adjusted_frame[metric] = effective_metric(
            adjusted_frame, metric, higher_is_better=HIGHER_IS_BETTER[metric]
        )
    adjusted_frame["status"] = COMPLETED
    adjusted = summarize(adjusted_frame, cell_columns=cell_columns)
    adjusted["metric_convention"] = (
        "feasibility_adjusted (decision convention: an infeasible mission yields no information)"
    )
    _write(adjusted, "feasibility_adjusted")

    # Where does incorporating feasibility change the preferred platform?
    key = [*cell_columns, "metric", "platform_a", "platform_b"]
    flips = conditional[[*key, "preferred_platform", "mean_difference"]].merge(
        adjusted[[*key, "preferred_platform", "mean_difference"]],
        on=key,
        suffixes=("_conditional", "_adjusted"),
    )
    flips = flips[flips["preferred_platform_conditional"] != flips["preferred_platform_adjusted"]]
    flips = flips.merge(
        two_part[[*cell_columns, PLATFORM_COL, "p_feasible"]].rename(
            columns={PLATFORM_COL: "platform_a", "p_feasible": "p_feasible_a"}
        ),
        on=[*cell_columns, "platform_a"],
        how="left",
    ).merge(
        two_part[[*cell_columns, PLATFORM_COL, "p_feasible"]].rename(
            columns={PLATFORM_COL: "platform_b", "p_feasible": "p_feasible_b"}
        ),
        on=[*cell_columns, "platform_b"],
        how="left",
    )
    _write(flips, "feasibility_flips")

    # Pareto: P(feasible) against performance conditional on feasibility.
    pareto_rows = []
    for metric in ECOLOGICAL_METRICS:
        column = f"{metric}__conditional_mean"
        if column not in two_part:
            continue
        higher = HIGHER_IS_BETTER[metric]
        for key_values, cell in two_part.groupby(cell_columns):
            points = cell[[PLATFORM_COL, "p_feasible", column]].dropna()
            for _, row in points.iterrows():
                dominated = any(
                    (other["p_feasible"] >= row["p_feasible"])
                    and (
                        (other[column] >= row[column]) if higher else (other[column] <= row[column])
                    )
                    and (
                        other["p_feasible"] > row["p_feasible"]
                        or (other[column] > row[column] if higher else other[column] < row[column])
                    )
                    for _, other in points.iterrows()
                )
                pareto_rows.append(
                    {
                        **dict(zip(cell_columns, key_values, strict=True)),
                        "metric": metric,
                        PLATFORM_COL: row[PLATFORM_COL],
                        "p_feasible": float(row["p_feasible"]),
                        "conditional_mean": float(row[column]),
                        "on_pareto_frontier": not dominated,
                    }
                )
    _write(pd.DataFrame(pareto_rows), "pareto_feasibility_performance")
    return checks


# --------------------------------------------------------------------------
# Equivalence-threshold sensitivity
# --------------------------------------------------------------------------

_EQUIVALENCE_SOURCES = (
    "core_comparison",
    "microphone_ladder",
    "ugv_allocation",
    "attrition_threshold",
)


def analysis_equivalence() -> list[CheckResult]:
    frames = []
    for name in _EQUIVALENCE_SOURCES:
        path = DATA / f"{name}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            frame["analysis_table"] = name
            frames.append(frame)
    if not frames:
        return [CheckResult("equivalence inputs present", False, "no contrast tables written yet")]
    table = pd.concat(frames, ignore_index=True, sort=False)

    counts, stability = [], []
    verdicts: dict[float, pd.Series] = {}
    for threshold in EQUIVALENCE_GRID:
        equivalent = classify_equivalent(table["mean_difference"], threshold)
        preferred = np.where(
            equivalent,
            "equivalent",
            np.where(
                (table["mean_difference"] > 0) == table["higher_is_better"],
                table["platform_a"],
                table["platform_b"],
            ),
        )
        verdicts[threshold] = pd.Series(preferred, index=table.index)
        for (source, metric), cell in table.assign(_p=preferred).groupby(
            ["analysis_table", "metric"]
        ):
            counts.append(
                {
                    "equivalence_threshold": threshold,
                    "analysis_table": source,
                    "metric": metric,
                    "n_contrasts": int(len(cell)),
                    "n_equivalent": int((cell["_p"] == "equivalent").sum()),
                    "proportion_equivalent": float((cell["_p"] == "equivalent").mean()),
                    **{
                        f"wins_{p}": int((cell["_p"] == p).sum())
                        for p in ("static", "uav", "ugv", "ugv_array")
                    },
                }
            )
    _write(pd.DataFrame(counts), "equivalence_threshold")

    verdict_frame = pd.DataFrame({f"threshold_{t:g}": v for t, v in verdicts.items()})
    stable = verdict_frame.nunique(axis=1) == 1
    stability = table[
        ["analysis_table", "metric", "platform_a", "platform_b", "mean_difference"]
    ].join(verdict_frame)
    stability["stable_across_grid"] = stable
    _write(stability, "preference_stability")

    transitions = []
    grid = list(EQUIVALENCE_GRID)
    for lower, upper in zip(grid, grid[1:], strict=False):
        became = (verdicts[lower] != "equivalent") & (verdicts[upper] == "equivalent")
        row = {
            "from_threshold": lower,
            "to_threshold": upper,
            "n_became_equivalent": int(became.sum()),
        }
        for platform in ("static", "uav", "ugv", "ugv_array"):
            row[f"lost_by_{platform}"] = int((verdicts[lower][became] == platform).sum())
        transitions.append(row)
    _write(pd.DataFrame(transitions), "equivalence_transitions")

    effects = table[["analysis_table", "metric", "mean_difference"]].copy()
    effects["absolute_difference"] = effects["mean_difference"].abs()
    _write(effects, "effect_size_distribution")

    quantiles = (
        effects.groupby(["analysis_table", "metric"])["absolute_difference"]
        .quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        .unstack()
    )
    quantiles.columns = [f"q{int(q * 100):02d}" for q in quantiles.columns]
    _write(quantiles.reset_index(), "effect_size_quantiles")

    return [
        CheckResult(
            "equivalence grid reclassifies every contrast",
            len(counts) > 0,
            f"{len(table)} contrasts reclassified at {len(EQUIVALENCE_GRID)} thresholds; "
            f"{float(stable.mean()):.1%} keep an identical verdict across the whole grid",
        )
    ]


# --------------------------------------------------------------------------
# Seed stability
# --------------------------------------------------------------------------


def analysis_stability() -> list[CheckResult]:
    try:
        second = load_manifest_results(RESULTS, "paper_f_seed_stability")
    except FileNotFoundError:
        return [CheckResult("seed-stability arm present", False, "not run")]
    cell_columns = ["factor_context", "factor_attenuation", "factor_duration"]
    table = summarize(second, cell_columns=cell_columns)
    table["master_seed"] = design.STABILITY_SEED
    _write(table, "seed_stability")

    primary = (
        pd.read_csv(DATA / "core_comparison.csv")
        if (DATA / "core_comparison.csv").exists()
        else None
    )
    if primary is None:
        return [CheckResult("seed-stability comparison", False, "core_comparison.csv missing")]

    key = [*cell_columns, "metric", "platform_a", "platform_b"]
    joined = primary[[*key, "preferred_platform"]].merge(
        table[[*key, "preferred_platform"]], on=key, suffixes=("_seed1", "_seed2")
    )
    agree = (joined["preferred_platform_seed1"] == joined["preferred_platform_seed2"]).mean()
    _write(joined, "seed_stability_agreement")
    return [
        CheckResult(
            "platform ordering is stable across master seeds",
            bool(agree >= 0.9),
            f"{agree:.1%} of {len(joined)} contrasts keep the same preferred platform "
            f"at a second master seed",
            {"agreement": float(agree)},
        )
    ]


# --------------------------------------------------------------------------
# G: acoustic masking against behavioural disturbance
# --------------------------------------------------------------------------

DISTURBANCE_MODEL = {
    "masking_only": "legacy_impulse",
    "behaviour_only": "trajectory_state",
    "both_mechanisms": "trajectory_state",
}


def analysis_disturbance() -> list[CheckResult]:
    """Separate the observation-process cost from the latent-process one."""
    frame = load_manifest_results(RESULTS, "paper_g_disturbance")
    cell_columns = ["factor_context", "factor_duration", "factor_disturbance"]
    done = frame[frame["status"] == COMPLETED]

    checks = [
        check_paired_truth_within_groups(frame),
        check_platform_column_is_the_manifest_identity(frame),
        check_ugv_array_distinct_from_ugv(frame),
        check_swept_categorical_reached_model(
            frame,
            factor_column="factor_disturbance",
            realized_column="disturbance_model",
            expected=DISTURBANCE_MODEL,
        ),
        # `factor_disturbance` is a cell column here, so the programme-wide
        # `ignore` must NOT apply: this is the one analysis where pooling
        # across disturbance would erase the effect being measured.
        check_every_varied_factor_is_a_cell_column(frame, cell_columns=cell_columns),
    ]

    # The configured flag is not evidence that any call was actually
    # suppressed. Assert the mechanism fired, and that it did not fire where
    # it was switched off.
    suppressed = done.groupby("factor_disturbance")["suppressed_call_fraction"].mean()
    checks.append(
        CheckResult(
            "behavioural suppression fired only where it was enabled",
            bool(
                suppressed.get("masking_only", 1.0) == 0.0
                and suppressed.get("behaviour_only", 0.0) > 0.0
                and suppressed.get("both_mechanisms", 0.0) > 0.0
            ),
            f"suppressed call fraction {suppressed.round(4).to_dict()}",
        )
    )

    # An immobile platform has neither self-noise nor an approach, so it is the
    # negative control: any movement here would be a defect, not a finding.
    static = done[done[PLATFORM_COL] == "static"]
    spread = static.groupby("factor_disturbance")["n_detections"].mean()
    checks.append(
        CheckResult(
            "static is unaffected by either mechanism",
            bool(spread.max() - spread.min() < 1e-9),
            f"static detections across mechanisms {spread.round(1).to_dict()}",
        )
    )

    table = summarize(
        frame, cell_columns=cell_columns, metrics=[*ECOLOGICAL_METRICS, "n_detections"]
    )
    _write(table, "disturbance_mechanisms")

    # The mechanism split per platform, which is what the figure draws: how much
    # of each platform's loss is self-noise and how much is animal behaviour.
    split = done.groupby([PLATFORM_COL, "factor_disturbance"])[
        ["n_detections", "support_richness_recall", "source_recall", "suppressed_call_fraction"]
    ].agg(["mean", "count"])
    split.columns = [f"{a}_{b}" for a, b in split.columns]
    split = split.reset_index()
    baseline = split[split["factor_disturbance"] == "masking_only"].set_index(PLATFORM_COL)
    for column in ("n_detections_mean", "support_richness_recall_mean", "source_recall_mean"):
        split[f"{column}_rel_masking_only"] = split.apply(
            lambda r, c=column: (
                r[c] / baseline.loc[r[PLATFORM_COL], c]
                if baseline.loc[r[PLATFORM_COL], c]
                else float("nan")
            ),
            axis=1,
        )
    _write(split, "disturbance_mechanism_split")
    checks.append(check_denominators_present(table, mean_columns=["mean_a", "mean_b"]))
    return checks


# --------------------------------------------------------------------------
# H: propagation-formulation robustness
# --------------------------------------------------------------------------

PATH_FORMULATION = {"midpoint": "midpoint", "path_integrated": "path-integrated"}


def _formulation(level: str) -> str:
    if level == "veg0_shared":
        return "identical at zero"
    return "path-integrated" if level.startswith("path_integrated") else "midpoint"


def analysis_propagation() -> list[CheckResult]:
    """Does swapping the vegetation-path formulation reorder the platforms?"""
    frame = load_manifest_results(RESULTS, "paper_h_propagation")
    cell_columns = ["factor_context", "factor_duration", "factor_propagation"]
    done = frame[frame["status"] == COMPLETED].copy()
    done["path_formulation"] = done["factor_propagation"].map(_formulation)

    checks = [
        check_paired_truth_within_groups(frame),
        check_platform_column_is_the_manifest_identity(frame),
        check_every_varied_factor_is_a_cell_column(
            frame, cell_columns=cell_columns, ignore=["factor_disturbance"]
        ),
    ]

    # There is no realized column for the path model, so equality cannot be
    # checked. What can be checked is that the swap had an effect: the two
    # formulations are identical only on homogeneous canopy, so agreement at a
    # matched non-zero coefficient would mean the swap never reached the model.
    paired = (
        done[done["realized_veg_attenuation_db_per_m"] > 0]
        .groupby(["realized_veg_attenuation_db_per_m", "path_formulation"])["n_detections"]
        .mean()
        .unstack()
    )
    differs = (
        (paired["midpoint"] - paired["path-integrated"]).abs() > 1e-9
        if {"midpoint", "path-integrated"} <= set(paired.columns)
        else pd.Series(dtype=bool)
    )
    checks.append(
        CheckResult(
            "the path-model swap reaches the observation model",
            bool(len(differs) and differs.all()),
            f"{int(differs.sum())} of {len(differs)} matched coefficients give different "
            f"detection counts; agreement would mean the swap was inert",
        )
    )

    table = summarize(
        frame, cell_columns=cell_columns, metrics=[*ECOLOGICAL_METRICS, "n_detections"]
    )
    table["path_formulation"] = table["factor_propagation"].map(_formulation)
    table["veg_attenuation_db_per_m"] = table["factor_propagation"].map(
        done.groupby("factor_propagation")["realized_veg_attenuation_db_per_m"].first()
    )
    _write(table, "propagation_robustness")

    # The question the figure must answer: at a matched coefficient, does the
    # preferred platform ever change between formulations?
    keyed = table[table["factor_propagation"] != "veg0_shared"]
    pivot = keyed.pivot_table(
        index=[
            "factor_context",
            "factor_duration",
            "veg_attenuation_db_per_m",
            "metric",
            "platform_a",
            "platform_b",
        ],
        columns="path_formulation",
        values="preferred_platform",
        aggfunc="first",
    ).dropna()
    if len(pivot):
        pivot["formulation_changes_preference"] = pivot["midpoint"] != pivot["path-integrated"]
        _write(pivot.reset_index(), "propagation_preference_changes")
        checks.append(
            CheckResult(
                "formulation-induced preference changes are counted",
                True,
                f"{int(pivot['formulation_changes_preference'].sum())} of {len(pivot)} matched "
                f"contrasts change preferred platform between formulations",
            )
        )
    checks.append(check_denominators_present(table, mean_columns=["mean_a", "mean_b"]))
    return checks


BUILDERS = {
    "b": analysis_b,
    "c": analysis_c,
    "d": analysis_d,
    "attrition": analysis_attrition,
    "feasibility": analysis_feasibility,
    "equivalence": analysis_equivalence,
    "stability": analysis_stability,
    "disturbance": analysis_disturbance,
    "propagation": analysis_propagation,
}


def write_quality_control(checks: Sequence[CheckResult]) -> Path:
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    path = ANALYSIS / "quality_control.md"
    passed = sum(c.passed for c in checks)
    lines = [
        "# Quality control — paper_v1",
        "",
        "Generated by `scripts/analyze_paper_v1.py`, against the realized",
        "replication tables rather than the manifests. A failure affecting a",
        "headline conclusion blocks that conclusion, not merely the check.",
        "",
        f"**{passed} of {len(checks)} checks passed.**",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for check in checks:
        detail = str(check.detail).replace("|", "\\|")
        lines.append(f"| {check.name} | {'PASS' if check.passed else 'FAIL'} | {detail} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {path.relative_to(REPO)}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None, choices=list(BUILDERS))
    args = parser.parse_args()

    checks: list[CheckResult] = []
    for name in args.only or list(BUILDERS):
        print(f"{name}:")
        try:
            checks.extend(BUILDERS[name]())
        except FileNotFoundError as exc:
            print(f"  skipped: {exc}")
            checks.append(CheckResult(f"{name} inputs present", False, str(exc)))

    write_quality_control(checks)
    failed = [c for c in checks if not c.passed]
    if failed:
        print(f"\n{len(failed)} quality-control check(s) failed:")
        for check in failed:
            print(f"  {check}")
    else:
        print(f"\nall {len(checks)} quality-control checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

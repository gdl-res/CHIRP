"""Build the core_v3 analysis tables.

    python scripts/analyze_core_v3.py
    python scripts/analyze_core_v3.py --only static_mics

Reads ``results/core_v3`` and writes ``analysis/core_v3/data/*.csv`` plus
``quality_control.md``. Writes nothing under ``results/``.

Reuses the sensitivity programme's pairing, feasibility and quality-control
machinery unchanged (``scripts/sensitivity/{core,qc}.py``); only the three
programmes' own table builders are new.

The three questions:

* **B** -- does the core comparison hold at a defensible attenuation, and across
  survey windows longer than a day?
* **C** -- does the UGV array's advantage survive giving static stations the same
  microphones, and how much of it is count versus per-microphone quality?
* **D** -- what does the UGV do when terrain is not the binding constraint, and
  is more spatial coverage worth the temporal replication it costs?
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
    PLATFORM_COL,
    add_context_attributes,
    attach_reference,
    feasibility_table,
    load_manifest_results,
    paired_rows,
    probability_best_frame,
)
from sensitivity.qc import (  # noqa: E402
    CheckResult,
    check_no_accidental_pooling,
    check_paired_truth_within_groups,
    check_platform_column_is_the_manifest_identity,
    check_swept_parameter_reached_model,
)

RESULTS = REPO / "results" / "core_v3"
ANALYSIS = REPO / "analysis" / "core_v3"
DATA = ANALYSIS / "data"

DEFAULT_EQUIVALENCE = 0.02
N_BOOT = 2000
BOOTSTRAP_SEED = 20260902

#: Vegetation attenuation each level stands for, in dB/m.
ATTENUATION_VALUES = {"none": 0.0, "moderate": 0.02, "dense": 0.05}
DURATION_DAYS = {"d1": 1, "d7": 7, "d30": 30}


def _classify(differences: pd.Series, threshold: float) -> pd.Series:
    if threshold <= 0.0:
        return differences.abs() == 0.0
    return differences.abs() <= threshold


def _write(frame: pd.DataFrame, name: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"  wrote {path.relative_to(REPO)}  ({len(frame)} rows)")
    return path


def _attach_platform_means(
    contrasts: pd.DataFrame, frame: pd.DataFrame, *, cell_columns: Sequence[str]
) -> pd.DataFrame:
    """Each platform's conditional mean and denominator, for both sides."""
    if contrasts.empty:
        return contrasts
    feasibility = feasibility_table(frame, cell_columns=cell_columns)
    best = probability_best_frame(frame, cell_columns=cell_columns)
    out = contrasts
    for side in ("a", "b"):
        key = f"platform_{side}"
        metric_cols = [
            c for c in feasibility.columns if c.endswith(("__conditional_mean", "__n"))
        ]
        out = out.merge(
            feasibility[[*cell_columns, PLATFORM_COL, "p_feasible", *metric_cols]],
            how="left",
            left_on=[*cell_columns, key],
            right_on=[*cell_columns, PLATFORM_COL],
        ).drop(columns=[PLATFORM_COL]).rename(columns={"p_feasible": f"p_feasible_{side}"})
        out[f"mean_{side}"] = [
            row.get(f"{row['metric']}__conditional_mean", np.nan) for _, row in out.iterrows()
        ]
        out[f"n_{side}"] = [
            row.get(f"{row['metric']}__n", np.nan) for _, row in out.iterrows()
        ]
        out = out.drop(columns=[c for c in out.columns
                                if c.endswith(("__conditional_mean", "__n"))])
        out = out.merge(
            best.rename(columns={"probability_best": f"probability_best_{side}"}),
            how="left",
            left_on=[*cell_columns, "metric", key],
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
    """The standard contrast table: effect, interval, and both platforms' means."""
    rows = paired_rows(
        frame, cell_columns=cell_columns, metrics=metrics, contrasts=contrasts,
        n_boot=N_BOOT, seed=BOOTSTRAP_SEED,
    )
    if rows.empty:
        return rows
    rows = _attach_platform_means(rows, frame, cell_columns=cell_columns)
    rows["equivalence_threshold"] = DEFAULT_EQUIVALENCE
    rows["practically_equivalent"] = _classify(rows["mean_difference"], DEFAULT_EQUIVALENCE)
    rows["preferred_platform"] = np.where(
        rows["practically_equivalent"], "equivalent",
        np.where(
            (rows["mean_difference"] > 0) == rows["higher_is_better"],
            rows["platform_a"], rows["platform_b"],
        ),
    )
    if "factor_attenuation" in rows.columns:
        rows["veg_attenuation_db_per_m"] = rows["factor_attenuation"].map(ATTENUATION_VALUES)
    if "factor_duration" in rows.columns:
        rows["survey_days"] = rows["factor_duration"].map(DURATION_DAYS)
    return add_context_attributes(rows)


# --------------------------------------------------------------------------
# B: core comparison across attenuation and survey window
# --------------------------------------------------------------------------


def analysis_b() -> list[CheckResult]:
    frame = load_manifest_results(RESULTS, "core_b_comparison")
    checks = [
        check_paired_truth_within_groups(frame),
        check_platform_column_is_the_manifest_identity(frame),
    ]
    cell_columns = ["factor_context", "factor_attenuation", "factor_duration"]
    table = summarize(frame, cell_columns=cell_columns)
    _write(table, "core_comparison")
    checks.append(
        check_no_accidental_pooling(
            table, cell_columns=cell_columns,
            expected_cells=len(design.CTX_A9) * len(ATTENUATION_VALUES) * len(DURATION_DAYS),
        )
    )
    return checks


# --------------------------------------------------------------------------
# C: static microphone ladder
# --------------------------------------------------------------------------


def analysis_c() -> list[CheckResult]:
    """Static with 1/2/4 microphones against the UGV array at equal hardware."""
    sweep = load_manifest_results(RESULTS, "core_c_static_mics")
    array_ref = load_manifest_results(RESULTS, "core_c_reference")
    mobile_ref = load_manifest_results(RESULTS, "core_c_mobile_reference")

    # The UGV-array reference carries its gain model in `factor_ugv_array_gain`
    # rather than in the platform factor, so it is relabelled to keep one
    # platform identity per column -- otherwise both gain models would appear
    # as `ugv_array` and be silently averaged.
    array_ref = array_ref.copy()
    array_ref[PLATFORM_COL] = array_ref["factor_ugv_array_gain"]
    reference = pd.concat([array_ref, mobile_ref], ignore_index=True, sort=False)

    sweep_factors = ["factor_static_array", "factor_static_mic_quality"]
    combined, checks = attach_reference(sweep, reference, sweep_factors=sweep_factors)
    checks.append(check_paired_truth_within_groups(combined))

    cell_columns = [
        "factor_context", "factor_attenuation", "factor_duration", *sweep_factors
    ]
    swept = sorted(sweep[PLATFORM_COL].unique())
    comparators = sorted(reference[PLATFORM_COL].unique())
    table = summarize(
        combined, cell_columns=cell_columns,
        contrasts=[(a, b) for a in swept for b in comparators],
    )
    # The realized hardware, so a reader never has to decode a level name.
    counts = {
        "n1": 1, "n2_phys": 2, "n4_phys": 4, "n2_opti": 2, "n4_opti": 4,
    }
    gains = {
        name: design.array_gain_for(count, "optimistic" if name.endswith("opti") else "physical")
        for name, count in counts.items()
    }
    table["static_microphones"] = table["factor_static_array"].map(counts)
    table["static_array_gain_db"] = table["factor_static_array"].map(gains)
    table["static_self_noise_db"] = table["factor_static_mic_quality"].map(
        design.STATIC_MIC_QUALITY_DB
    )
    _write(table, "static_microphone_ladder")

    checks.append(
        check_swept_parameter_reached_model(
            sweep, factor_column="factor_static_array",
            realized_column="realized_sensor_array_size",
            expected={name: float(count) for name, count in counts.items()},
        )
    )
    checks.append(
        check_swept_parameter_reached_model(
            sweep, factor_column="factor_static_mic_quality",
            realized_column="realized_sensor_self_noise_db",
            expected=dict(design.STATIC_MIC_QUALITY_DB),
        )
    )
    return checks


# --------------------------------------------------------------------------
# D: UGV opportunity search
# --------------------------------------------------------------------------


def analysis_d() -> list[CheckResult]:
    sweep = load_manifest_results(RESULTS, "core_d_ugv_opportunity")
    reference = load_manifest_results(RESULTS, "core_d_reference")

    sweep_factors = ["factor_ugv_waypoints", "factor_ugv_mast", "factor_ugv_policy"]
    combined, checks = attach_reference(sweep, reference, sweep_factors=sweep_factors)
    checks.append(check_paired_truth_within_groups(combined))

    cell_columns = [
        "factor_community_vertical", "factor_backdrop", "factor_duration", *sweep_factors
    ]
    table = summarize(
        combined, cell_columns=cell_columns,
        contrasts=[("ugv", other) for other in ("static", "uav")],
    )
    table["ugv_waypoint_multiplier"] = table["factor_ugv_waypoints"].str.removeprefix("wx")
    table["ugv_mast_height_m"] = table["factor_ugv_mast"].map(
        {design.level_name("mast", h): h for h in design.UGV_MAST_HEIGHTS_M}
    )
    _write(table, "ugv_opportunity")

    # The realized coverage, which is what the waypoint axis actually buys: the
    # requested count is scaled by survey area and then bounded by endurance, so
    # neither the level name nor the configured value is the quantity of
    # interest.
    coverage_columns = [
        c for c in ("waypoints_planned", "waypoints_visited", "n_passes", "n_sorties",
                    "realized_mast_height_m", "distance_m", "travel_time_s")
        if c in sweep.columns
    ]
    coverage = (
        sweep[sweep["status"] == "completed"]
        .groupby([*cell_columns, PLATFORM_COL])[coverage_columns]
        .agg(["mean", "count"])
    )
    coverage.columns = [f"{a}_{b}" for a, b in coverage.columns]
    _write(coverage.reset_index(), "ugv_realized_coverage")

    checks.append(
        check_swept_parameter_reached_model(
            sweep, factor_column="factor_ugv_mast",
            realized_column="realized_mast_height_m",
            expected={design.level_name("mast", h): h for h in design.UGV_MAST_HEIGHTS_M},
        )
    )
    checks.append(
        check_no_accidental_pooling(
            table, cell_columns=cell_columns,
            expected_cells=(
                len(design.VERTICAL_COMMUNITY_LEVELS) * len(design.BACKDROP_LEVELS) * 2
                * len(design.UGV_WAYPOINT_LEVELS) * len(design.UGV_MAST_LEVELS)
                * len(design.UGV_POLICY_LEVELS)
            ),
        )
    )
    return checks


BUILDERS = {"core_comparison": analysis_b, "static_mics": analysis_c, "ugv_opportunity": analysis_d}


def write_quality_control(checks: list[CheckResult]) -> None:
    lines = [
        "# Quality control — core_v3",
        "",
        "Generated by `scripts/analyze_core_v3.py`, against the realized",
        "replication tables rather than the manifests.",
        "",
        f"**{sum(c.passed for c in checks)} of {len(checks)} checks passed.**",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    for check in checks:
        lines.append(
            f"| {check.name} | {'PASS' if check.passed else 'FAIL'} | "
            f"{check.detail.replace('|', chr(92) + '|')} |"
        )
    lines.append("")
    (ANALYSIS / "quality_control.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {(ANALYSIS / 'quality_control.md').relative_to(REPO)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=None, choices=list(BUILDERS))
    args = parser.parse_args()

    ANALYSIS.mkdir(parents=True, exist_ok=True)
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
            print(f"  - {check}")
    else:
        print(f"\nall {len(checks)} quality-control checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

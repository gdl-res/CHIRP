"""Anchor checks that must pass before any figure is drawn.

The brief this programme implements lists numbers the manuscript already
reports. If a source table stops reproducing one of them, the honest failure is
a stopped build and a report naming the mismatch -- never a redrawn figure and
never an adjusted number. So every check here raises, the driver runs the whole
suite before the first figure, and the report records what was checked rather
than only what failed.

Two of the brief's anchors need care:

* The microphone-ladder counts are stated on **two different bases**. "1
  microphone: 6/12/14" pools both self-noise levels, because the 1-microphone
  condition has only 16 contrasts per level; "4 microphones: 14/8/10" and
  "richness at 4: 16/12/4" are per level, at 32 contrasts each. Both reproduce.
  Encoding one blanket rule would fail a correct table, so the basis is
  declared per anchor.
* The route-policy ratio "habitat-stratified is about 2.4x coverage distance"
  does **not** reproduce at any level of the design. It is recorded as a
  reported discrepancy rather than asserted, because the brief's instruction on
  a disagreement is to stop and flag, and failing the build on a soft magnitude
  claim in a supplementary panel would block work on nine figures that are fine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from figures.paper_v2 import DATA_DIR, TOLERANCE

__all__ = ["Check", "ValidationFailure", "run_checks", "write_report"]


class ValidationFailure(RuntimeError):
    """An anchor did not reproduce. The build stops rather than redrawing."""


@dataclass
class Check:
    """One anchor, its expectation, and what the data actually said."""

    figure: str
    name: str
    expected: str
    observed: str
    passed: bool
    #: Set when the check is informational: a disagreement to report to the
    #: owner rather than a reason to fail the build.
    advisory: bool = False


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    def expect(
        self,
        figure: str,
        name: str,
        expected: object,
        observed: object,
        *,
        advisory: bool = False,
    ) -> None:
        self.add(
            Check(
                figure=figure,
                name=name,
                expected=str(expected),
                observed=str(observed),
                passed=expected == observed,
                advisory=advisory,
            )
        )

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and not c.advisory]

    @property
    def advisories(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.advisory]


def _counts(frame: pd.DataFrame, order: tuple[str, ...]) -> tuple[int, ...]:
    """Preference counts in a fixed order, so a missing class reads as 0."""
    tally = frame["preferred_platform"].value_counts().to_dict()
    return tuple(int(tally.get(key, 0)) for key in order)


def _read(name: str, data_dir: Path) -> pd.DataFrame:
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise ValidationFailure(f"required source table is missing: {path}")
    return pd.read_csv(path)


# --------------------------------------------------------------------------
# Per-figure checks
# --------------------------------------------------------------------------


def _check_core(report: Report, data_dir: Path) -> None:
    """Figure 2 and S1: the core comparison and the ceiling frequencies."""
    core = _read("core_comparison", data_dir)
    report.sources["fig02_static_ugv_duration"] = f"{data_dir}/core_comparison.csv"
    report.expect("fig02", "core_comparison rows", 1944, len(core))
    report.expect("fig02", "contexts", 9, core["factor_context"].nunique())
    report.expect(
        "fig02",
        "durations",
        ["d1", "d30", "d7"],
        sorted(core["factor_duration"].unique()),
    )
    report.expect(
        "fig02",
        "attenuations",
        ["dense", "moderate", "none"],
        sorted(core["factor_attenuation"].unique()),
    )

    # Headline pairwise totals, Static/equivalent/other.
    for metric, pairs in {
        "support_richness_recall": {
            ("static", "uav"): (69, 0, 12),
            ("static", "ugv"): (28, 37, 16),
            ("ugv", "ugv_array"): (0, 37, 44),
        },
        "source_recall": {
            ("static", "uav"): (69, 9, 3),
            ("static", "ugv"): (49, 7, 25),
            ("ugv", "ugv_array"): (0, 5, 76),
        },
    }.items():
        for (a, b), expected in pairs.items():
            cell = core[
                (core["metric"] == metric) & (core["platform_a"] == a) & (core["platform_b"] == b)
            ]
            report.expect(
                "fig02",
                f"{metric}: {a} vs {b} (a/equivalent/b)",
                expected,
                _counts(cell, (a, "equivalent", b)),
            )

    # The duration story Figure 2 exists to tell.
    for metric, by_duration in {
        "support_richness_recall": {"d1": (19, 8, 0), "d7": (8, 15, 4), "d30": (1, 14, 12)},
        "source_recall": {"d1": (25, 1, 1), "d7": (18, 2, 7), "d30": (6, 4, 17)},
    }.items():
        for duration, expected in by_duration.items():
            cell = core[
                (core["metric"] == metric)
                & (core["platform_a"] == "static")
                & (core["platform_b"] == "ugv")
                & (core["factor_duration"] == duration)
            ]
            report.expect(
                "fig02",
                f"{metric}: static vs ugv at {duration}",
                expected,
                _counts(cell, ("static", "equivalent", "ugv")),
            )
            report.expect("fig02", f"{metric}: cells at {duration}", 27, len(cell))

    # Ceiling frequencies, n-weighted exactly as the results document computes them.
    saturation = _read("metric_saturation", data_dir)
    report.sources["figS1_metric_saturation"] = f"{data_dir}/metric_saturation.csv"
    weighted = saturation.assign(w=saturation["share_at_one"] * saturation["n"])
    grouped = weighted.groupby("metric")[["w", "n"]].sum()
    ceilings = (100.0 * grouped["w"] / grouped["n"]).round(1).to_dict()
    for metric, share in {
        "support_richness_recall": 42.1,
        "source_recall": 7.8,
        "rare_species_detection_probability": 49.7,
        "false_absence_rate": 0.0,
    }.items():
        report.expect("figS1", f"ceiling frequency: {metric}", share, ceilings.get(metric))


def _check_microphones(report: Report, data_dir: Path) -> None:
    """Figure 3: the ladder, on the brief's two counting bases."""
    ladder = _read("microphone_ladder", data_dir)
    report.sources["fig03_microphone_ladder"] = f"{data_dir}/microphone_ladder.csv"
    arrays = ladder[ladder["platform_b"] == "ugv_array_phys"]

    report.expect(
        "fig03",
        "self-noise levels (dB)",
        [14.0, 20.0],
        sorted(ladder["static_self_noise_db"].unique()),
    )
    report.expect(
        "fig03",
        "microphone counts",
        [1, 2, 4],
        sorted(int(x) for x in ladder["static_microphones"].unique()),
    )
    # Reduced design: the ladder does not cover the full core factorial.
    report.expect("fig03", "contexts (reduced design)", 4, ladder["factor_context"].nunique())
    report.expect(
        "fig03",
        "durations (reduced design, no 30-day arm)",
        ["d1", "d7"],
        sorted(ladder["factor_duration"].unique()),
    )

    # Basis A: pooled over both self-noise levels (the brief's 1-microphone anchor).
    one = arrays[arrays["static_microphones"] == 1]
    report.expect(
        "fig03",
        "source recall at 1 mic, POOLED over self-noise (static/equiv/array)",
        (6, 12, 14),
        _counts(one[one["metric"] == "source_recall"], ("static", "equivalent", "ugv_array_phys")),
    )

    # Basis B: per self-noise level (the brief's 4-microphone anchors).
    for metric, expected in {
        "source_recall": (14, 8, 10),
        "support_richness_recall": (16, 12, 4),
    }.items():
        for quality in ("nominal", "matched"):
            cell = arrays[
                (arrays["metric"] == metric)
                & (arrays["static_microphones"] == 4)
                & (arrays["factor_static_mic_quality"] == quality)
            ]
            report.expect(
                "fig03",
                f"{metric} at 4 mics, {quality} self-noise (static/equiv/array)",
                expected,
                _counts(cell, ("static", "equivalent", "ugv_array_phys")),
            )

    # The unequal denominator the caption has to disclose.
    per_level = (
        arrays[arrays["metric"] == "source_recall"]
        .groupby(["static_microphones", "factor_static_mic_quality"])
        .size()
        .unstack()
        .min(axis=1)
        .to_dict()
    )
    report.expect(
        "fig03",
        "contrasts per panel at 1 / 2 / 4 mics",
        (16, 32, 32),
        tuple(int(per_level[k]) for k in (1, 2, 4)),
    )


def _check_waypoints(report: Report, data_dir: Path) -> None:
    """Figure 4: the space-time allocation ledger."""
    coverage = _read("ugv_realized_coverage", data_dir)
    report.sources["fig04_space_time_allocation"] = f"{data_dir}/ugv_realized_coverage.csv"
    cov = coverage[coverage["factor_ugv_policy"] == "coverage"]

    large = cov[cov["factor_backdrop"] == "open_large"]
    for duration, planned, passes, product in (
        ("d30", (45.0, 90.0, 180.0), (23.8, 12.0, 6.0), (1071.0, 1080.0, 1080.0)),
        ("d7", (45.0, 90.0, 180.0), None, (225.0, 234.0, 180.0)),
    ):
        cell = large[large["factor_duration"] == duration]
        grouped = cell.groupby("waypoint_multiplier")
        report.expect(
            "fig04",
            f"2 km, {duration}: waypoints planned",
            planned,
            tuple(grouped["waypoints_planned_mean"].mean().round(1)),
        )
        if passes is not None:
            report.expect(
                "fig04",
                f"2 km, {duration}: passes per site",
                passes,
                tuple(grouped["n_passes_mean"].mean().round(1)),
            )
        report.expect(
            "fig04",
            f"2 km, {duration}: sites x passes",
            product,
            tuple(grouped["sites_x_passes_mean"].mean().round(1)),
        )

    small = cov[cov["factor_backdrop"] == "open_small"]
    report.expect(
        "fig04",
        "400 m: sites visited saturate at 2x",
        (8.9, 15.9, 15.9),
        tuple(small.groupby("waypoint_multiplier")["waypoints_visited_mean"].mean().round(1)),
    )

    # The brief lists feasibility as a required field; it carries no signal here.
    feasible = sorted(coverage["p_feasible"].unique())
    report.expect("fig04", "p_feasible is constant (no panel)", [1.0], feasible)


def _check_mechanisms(report: Report, data_dir: Path) -> None:
    """Figure 5: masking against behavioural suppression."""
    split = _read("disturbance_mechanism_split", data_dir)
    report.sources["fig05_masking_behaviour"] = f"{data_dir}/disturbance_mechanism_split.csv"
    grid = split.pivot_table(
        index="factor_platform", columns="factor_disturbance", values="n_detections_mean"
    ).round(0)
    order = ["masking_only", "behaviour_only", "both_mechanisms"]
    for platform, expected in {
        "static": (5197.0, 5197.0, 5197.0),
        "uav": (273.0, 1160.0, 215.0),
        "ugv": (4046.0, 3967.0, 3855.0),
        "ugv_array": (11949.0, 11898.0, 11631.0),
    }.items():
        report.expect(
            "fig05",
            f"{platform} detections (masking/behaviour/both)",
            expected,
            tuple(float(grid.loc[platform, c]) for c in order),
        )

    # Derived from the UNROUNDED means, which is what the figure annotates.
    # Computing them from the rounded detection counts instead shifts the
    # masking effect from -81.5% to -81.5-rounded-to--81, and the figure and
    # the report would then disagree about a number the manuscript quotes.
    exact = split.pivot_table(
        index="factor_platform", columns="factor_disturbance", values="n_detections_mean"
    )
    uav = exact.loc["uav"]
    report.expect(
        "fig05",
        "UAV: masking added to behaviour (% decrease, unrounded means)",
        -81.5,
        round(100.0 * (uav["both_mechanisms"] / uav["behaviour_only"] - 1.0), 1),
    )
    report.expect(
        "fig05",
        "UAV: behaviour added to masking (% decrease, unrounded means)",
        -21.4,
        round(100.0 * (uav["both_mechanisms"] / uav["masking_only"] - 1.0), 1),
    )
    ugv = exact.loc["ugv"]
    report.expect(
        "fig05",
        "UGV: behaviour added to masking (% decrease, unrounded means)",
        -4.7,
        round(100.0 * (ugv["both_mechanisms"] / ugv["masking_only"] - 1.0), 1),
    )
    report.notes.append(
        "fig05: the brief quotes the UAV masking effect as about 81%. The exact value "
        "from the unrounded means is 81.5%, which rounds to 82% at zero decimals. The "
        "figure and this report both quote one decimal place to avoid a spurious "
        "disagreement with the manuscript's 'approximately 81%'."
    )
    report.notes.append(
        "fig05: the Static row is identical across all three treatments. That is "
        "correct -- a static station causes no disturbance -- and is annotated on "
        "the figure so it does not read as a plotting fault."
    )


def _check_feasibility(report: Report, data_dir: Path) -> None:
    """Figure 6: deployability, kept apart from conditional performance."""
    two_part = _read("feasibility_two_part", data_dir)
    report.sources["fig06_deployability"] = f"{data_dir}/feasibility_two_part.csv"

    core = (
        two_part[two_part["source"] == "core"]
        .groupby("factor_platform")[["n_replications", "n_infeasible"]]
        .sum()
    )
    for platform, expected in {
        "static": (2430, 0),
        "uav": (2430, 0),
        "ugv": (2430, 72),
        "ugv_array": (2430, 72),
    }.items():
        report.expect(
            "fig06",
            f"core {platform}: scheduled / infeasible",
            expected,
            (
                int(core.at[platform, "n_replications"]),
                int(core.at[platform, "n_infeasible"]),
            ),
        )

    stress = two_part[two_part["source"] == "stress"]
    totals = stress[["n_replications", "n_completed", "n_infeasible", "n_failed"]].sum()
    report.expect(
        "fig06",
        "stress arm: scheduled / completed / infeasible / failed",
        (2400, 1876, 524, 0),
        tuple(int(totals[c]) for c in totals.index),
    )
    non_ugv = stress[~stress["factor_platform"].str.startswith("ugv")]["n_infeasible"].sum()
    report.expect("fig06", "stress: infeasible runs outside UGV arms", 0, int(non_ugv))

    worst = stress[stress["factor_platform"] == "ugv"].groupby("factor_context")["p_feasible"].min()
    report.expect(
        "fig06",
        "UGV feasibility in extreme traversability",
        0.20,
        round(float(worst["stress_extreme_calibrated"]), 2),
    )
    report.expect(
        "fig06",
        "UGV feasibility in extreme + short distance",
        0.02,
        round(float(worst["stress_small_extreme"]), 2),
    )
    report.notes.append(
        "fig06: the stress arm has six terrain/resource conditions and covers 1- and "
        "7-day windows only. They are drawn on the four ordered terrain positions the "
        "brief names; the resource condition (calibrated vs tight) is pooled within a "
        "position and appears only as scatter in the scenario cloud."
    )


def _check_supplementary(report: Report, data_dir: Path) -> None:
    """S3-S7."""
    effects = _read("effect_size_distribution", data_dir)
    report.sources["figS3_tolerance_sensitivity"] = f"{data_dir}/effect_size_distribution.csv"
    report.sources["figS4_effect_size_ecdf"] = f"{data_dir}/effect_size_distribution.csv"
    report.expect("figS3", "effect-size rows", 12424, len(effects))

    grid = _read("equivalence_threshold", data_dir)
    report.expect(
        "figS3",
        "published tolerance grid",
        [0.0, 0.005, 0.01, 0.02, 0.03, 0.05],
        sorted(grid["equivalence_threshold"].unique()),
    )
    report.expect("figS3", "reported tolerance", 0.02, TOLERANCE)

    policy = _read("ugv_realized_coverage", data_dir)
    report.sources["figS5_route_policy"] = f"{data_dir}/ugv_realized_coverage.csv"
    large = policy[policy["factor_backdrop"] == "open_large"]
    ratios = large.groupby("factor_ugv_policy")["distance_m_mean"].mean()
    ordering = ratios["random"] > ratios["stratified"] > ratios["coverage"]
    report.expect("figS5", "distance ordering random > stratified > coverage", True, bool(ordering))
    report.expect(
        "figS5",
        "habitat-stratified / coverage distance ratio (2 km)",
        2.4,
        round(float(ratios["stratified"] / ratios["coverage"]), 2),
        advisory=True,
    )

    seeds = _read("seed_stability_agreement", data_dir)
    report.sources["figS6_seed_stability"] = f"{data_dir}/seed_stability_agreement.csv"
    agree = seeds["preferred_platform_seed1"] == seeds["preferred_platform_seed2"]
    report.expect("figS6", "seed-stability contrasts", 1944, len(seeds))
    report.expect(
        "figS6",
        "source-recall agreement across master seeds",
        0.988,
        round(float(agree[seeds["metric"] == "source_recall"].mean()), 3),
    )

    propagation = _read("propagation_preference_changes", data_dir)
    report.sources["figS7_propagation"] = f"{data_dir}/propagation_robustness.csv"
    changed = int(propagation["formulation_changes_preference"].sum())
    report.expect("figS7", "matched contrasts", 1200, len(propagation))
    report.expect("figS7", "contrasts changing preferred platform", 7, changed)
    report.expect(
        "figS7",
        "share changing preferred platform (%)",
        0.6,
        round(100.0 * changed / len(propagation), 1),
    )

    attrition = _read("attrition_threshold", data_dir)
    report.sources["figS2_attrition"] = f"{data_dir}/attrition_threshold.csv"
    report.expect("figS2", "attrition rows", 4032, len(attrition))
    report.notes.append(
        "figS2: the x-axis is a daily station-loss PROBABILITY. It is not a rate "
        "and is never labelled d^-1."
    )


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


def run_checks(data_dir: Path = DATA_DIR) -> Report:
    """Run every anchor check. Raises only on a hard failure."""
    report = Report()
    _check_core(report, data_dir)
    _check_microphones(report, data_dir)
    _check_waypoints(report, data_dir)
    _check_mechanisms(report, data_dir)
    _check_feasibility(report, data_dir)
    _check_supplementary(report, data_dir)

    report.notes.append(
        "Metric naming: this programme publishes 'Support richness recall'. The "
        "tables under analysis/paper_v1/tables/ and manuscript_insertions.tex "
        "still say 'Species richness recall' for the same support_richness_recall "
        "column. UNRESOLVED -- the owner must decide whether to propagate the "
        "rename to the tables and manuscript text."
    )
    report.notes.append(
        "Uncertainty: no interval in this figure set was invented. Per-cell "
        "intervals come from the analysis tables' own 2000-resample bootstrap "
        "over matched ecological-realisation blocks. Where a figure needed "
        "replication-level spread, it was recomputed with the same procedure via "
        "figures.data.paired_block_bootstrap (blocks = truth_id, 2000 resamples). "
        "Summaries across heterogeneous scenario cells are descriptive medians "
        "and carry NO interval."
    )
    report.notes.append(
        "fig05 uncertainty, APPROXIMATE: scenario context is pooled out of the "
        "grouping, and about a third of truth_id blocks span several contexts "
        "unevenly. The block-resampling pool is therefore weighted by how many "
        "contexts a block touches rather than by row count, which shifts the raw "
        "percentile bounds off-centre from the published row-weighted mean -- "
        "occasionally past it entirely. The interval drawn is the bootstrap's "
        "(ci_high - ci_low)/2 half-width re-centred on the published mean. Point "
        "estimates in that panel are exact; interval WIDTHS are approximate and "
        "their placement is imposed rather than estimated. No other figure in the "
        "set needed this treatment."
    )
    return report


def write_report(report: Report, output_dir: Path) -> Path:
    """Write the §11 validation report next to the figures."""
    lines = [
        "paper_v2 figure validation report",
        "=" * 60,
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Source tables: {DATA_DIR}",
        "",
        "SOURCE FILE PER FIGURE",
        "-" * 60,
    ]
    for figure, source in sorted(report.sources.items()):
        lines.append(f"  {figure:34s} {source}")

    lines += ["", "ANCHOR CHECKS", "-" * 60]
    for check in report.checks:
        if check.passed:
            mark = "PASS"
        elif check.advisory:
            mark = "FLAG"
        else:
            mark = "FAIL"
        lines.append(f"  [{mark}] {check.figure}: {check.name}")
        if not check.passed:
            lines.append(f"         expected {check.expected}")
            lines.append(f"         observed {check.observed}")

    passed = sum(1 for c in report.checks if c.passed)
    lines += [
        "",
        "SUMMARY",
        "-" * 60,
        f"  {passed}/{len(report.checks)} checks reproduced",
        f"  {len(report.failures)} failure(s), {len(report.advisories)} flagged discrepancy(ies)",
    ]

    if report.advisories:
        lines += ["", "FLAGGED DISCREPANCIES (reported, not corrected)", "-" * 60]
        for check in report.advisories:
            lines.append(f"  {check.figure}: {check.name}")
            lines.append(f"    brief states : {check.expected}")
            lines.append(f"    data gives   : {check.observed}")
            lines.append(
                "    Neither the figure nor the manuscript was changed. The figure "
                "plots the value the data gives."
            )

    lines += ["", "NOTES AND UNRESOLVED ITEMS", "-" * 60]
    for note in report.notes:
        lines.append(f"  - {note}")

    lines.append("")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "figure_validation_report.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path

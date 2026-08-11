"""Render Tables S1-S10 for the manuscript's supporting information.

    python scripts/make_paper_v1_tables.py

Reads ``analysis/paper_v1/data/*.csv`` and writes
``analysis/paper_v1/tables/tableS*.{csv,tex}`` plus ``label_map.csv``.

Each table is emitted in both forms from one frame, so the machine-readable and
typeset versions cannot disagree. Typeset tables are truncated to a readable
length with the truncation stated in the caption; the CSV beside each one
always holds every row.

Every emitted table passes a token-level guard against internal experiment
identifiers, so a manuscript can never inherit a name like ``t1`` or
``prop_small_high``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from paper.labels import label_map_rows  # noqa: E402
from paper.tables import emit  # noqa: E402

DATA = REPO / "analysis" / "paper_v1" / "data"
OUT = REPO / "analysis" / "paper_v1" / "tables"
ANALYSIS = REPO / "analysis" / "paper_v1"

CONTRAST_COLUMNS = [
    "factor_context",
    "factor_attenuation",
    "factor_duration",
    "metric",
    "platform_a",
    "platform_b",
    "mean_a",
    "mean_b",
    "mean_difference",
    "ci_low",
    "ci_high",
    "probability_a_better",
    "preferred_platform",
    "n_pairs",
]


def _read(name: str) -> pd.DataFrame | None:
    path = DATA / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def main() -> int:
    offences: list[str] = []

    # --- S1: the experiments themselves ------------------------------------
    manifest = pd.read_csv(ANALYSIS / "run_manifest.csv")
    manifest = manifest.rename(
        columns={
            "manifest": "batch",
            "wall_clock_s": "wall clock (s)",
            "n_completed": "completed replications",
            "n_infeasible": "infeasible replications",
            "n_failed": "failed cells",
            "finished_utc": "finished (UTC)",
        }
    )
    offences += emit(
        manifest,
        stem="tableS01_experiments",
        out_dir=OUT,
        apply_labels=False,
        max_rows=30,
        caption=(
            "Every batch executed for the final programme, with its git commit, master seed, "
            "replication count, cell count, wall-clock time, and the separation of operationally "
            "infeasible replications from failed cells."
        ),
    )

    # --- S2 / S3: parameters -----------------------------------------------
    ecological = pd.DataFrame(
        [
            {
                "parameter": "Vegetation attenuation",
                "levels": "0, 0.02, 0.05 dB/m",
                "note": "Modelling convention; no coefficient here carries a citation",
            },
            {"parameter": "Survey window", "levels": "1, 7, 30 days", "note": ""},
            {
                "parameter": "Community vertical structure",
                "levels": "ground-, balanced-, canopy-dominated",
                "note": "Differ only in per-stratum occupancy",
            },
            {"parameter": "Call temporal regime", "levels": "common, rare", "note": ""},
            {
                "parameter": "Replications per cell",
                "levels": "30 (50 for the stress arm)",
                "note": "Paired within scenario on a shared latent truth",
            },
            {
                "parameter": "Bootstrap",
                "levels": "2000 resamples of truth blocks",
                "note": "Percentile interval; resamples matched blocks, never platform rows",
            },
            {
                "parameter": "Practical-equivalence tolerance",
                "levels": "0.02 (swept 0 to 0.05)",
                "note": "An effect-size tolerance, not a test of statistical equivalence",
            },
        ]
    )
    offences += emit(
        ecological,
        stem="tableS02_ecological_parameters",
        out_dir=OUT,
        apply_labels=False,
        caption="Ecological, acoustic and inferential parameters of the final programme.",
    )

    platform = pd.DataFrame(
        [
            {
                "parameter": "Static stations",
                "levels": "16 stations, 1-4 microphones",
                "note": "Microphone count swept; self-noise 20 or 14 dB",
            },
            {
                "parameter": "Static attrition",
                "levels": "0 to 0.5 per day",
                "note": "9 screening levels plus adaptive refinement",
            },
            {"parameter": "UAV", "levels": "hover recording, endurance-limited", "note": ""},
            {
                "parameter": "UGV waypoints",
                "levels": "1x, 2x, 4x nominal",
                "note": "Scaled by survey area before use",
            },
            {"parameter": "UGV mast height", "levels": "2, 5, 10 m", "note": ""},
            {
                "parameter": "UGV route policy",
                "levels": "coverage, random, habitat-stratified",
                "note": "",
            },
            {
                "parameter": "UGV array gain",
                "levels": "physical 10log10(N), or optimistic",
                "note": "Optimistic reproduces the repository's 9 dB at four microphones",
            },
            {
                "parameter": "Budget constraints",
                "levels": "equal calendar time, equal total cost, equal human labour",
                "note": "",
            },
        ]
    )
    offences += emit(
        platform,
        stem="tableS03_platform_parameters",
        out_dir=OUT,
        apply_labels=False,
        caption="Platform and operational parameters, and which of them were swept.",
    )

    # --- S4: the core comparison -------------------------------------------
    core = _read("core_comparison")
    if core is not None:
        offences += emit(
            core,
            stem="tableS04_core_comparison",
            out_dir=OUT,
            columns=CONTRAST_COLUMNS,
            caption=(
                "Complete pairwise summaries for the core comparison: 9 scenario contexts x 3 "
                "vegetation attenuations x 3 survey windows, four platform configurations, "
                "30 paired replications per cell."
            ),
        )
        saturation = _read("metric_saturation")
        if saturation is not None:
            share = (
                saturation.assign(w=saturation["share_at_one"] * saturation["n"])
                .groupby("metric")[["w", "n"]]
                .sum()
            )
            share["share at ceiling"] = (share["w"] / share["n"]).round(3)
            offences += emit(
                share[["share at ceiling"]].reset_index(),
                stem="tableS04b_metric_saturation",
                out_dir=OUT,
                caption=(
                    "Share of completed replications at the metric's upper bound. A censored "
                    "response compresses paired differences toward zero, so a tolerance rule "
                    "reports ties for a reason unrelated to platform performance."
                ),
            )

    # --- S5: the microphone ladder -----------------------------------------
    ladder = _read("microphone_ladder")
    if ladder is not None:
        offences += emit(
            ladder,
            stem="tableS05_microphone_ladder",
            out_dir=OUT,
            columns=[
                *CONTRAST_COLUMNS[:3],
                "factor_static_array",
                "factor_static_mic_quality",
                *CONTRAST_COLUMNS[3:],
            ],
            caption=(
                "Static microphone ladder against the UGV array at equal hardware. Microphones "
                "are unpriced in this cost model, so this is a capability comparison rather "
                "than a cost-matched procurement one."
            ),
        )
    crossovers = _read("microphone_crossovers")
    if crossovers is not None:
        offences += emit(
            crossovers,
            stem="tableS05b_microphone_crossovers",
            out_dir=OUT,
            caption=(
                "Smallest static microphone count at which the whole bootstrap interval falls "
                "inside the equivalence tolerance. 'Not reached' is distinguished from 'reached "
                "at four': the first is a statement about the range tested."
            ),
        )

    # --- S6: UGV realized coverage -----------------------------------------
    coverage = _read("ugv_realized_coverage")
    if coverage is not None:
        offences += emit(
            coverage,
            stem="tableS06_ugv_coverage",
            out_dir=OUT,
            columns=[
                "factor_backdrop",
                "factor_duration",
                "factor_ugv_waypoints",
                "factor_ugv_policy",
                "factor_ugv_mast",
                "waypoints_planned_mean",
                "waypoints_visited_mean",
                "n_passes_mean",
                "sites_x_passes_mean",
                "distance_m_mean",
                "p_feasible",
            ],
            caption=(
                "Realized UGV routing: waypoints planned and visited, repeated passes, their "
                "product, travel distance and feasibility, for every combination of the four "
                "levers."
            ),
        )

    # --- S7: attrition thresholds ------------------------------------------
    thresholds = _read("attrition_thresholds_summary")
    if thresholds is not None:
        offences += emit(
            thresholds,
            stem="tableS07_attrition_thresholds",
            out_dir=OUT,
            caption=(
                "Static-UGV attrition thresholds by survey window, budget constraint and metric. "
                "Each is reported as the interval the refined grid resolves, never as a point "
                "estimate the design cannot support."
            ),
        )

    # --- S8: feasibility ----------------------------------------------------
    two_part = _read("feasibility_two_part")
    if two_part is not None:
        keep = [
            "source",
            "factor_context",
            "factor_duration",
            "factor_platform",
            "n_replications",
            "n_completed",
            "n_infeasible",
            "n_failed",
            "p_feasible",
            "infeasible_reasons",
        ]
        offences += emit(
            two_part,
            stem="tableS08_feasibility",
            out_dir=OUT,
            columns=keep,
            caption=(
                "Two-part feasibility reporting: the probability a platform could be deployed "
                "at all, and the reasons it could not. Failed cells are held separate from "
                "infeasible replications throughout."
            ),
        )
    flips = _read("feasibility_flips")
    if flips is not None:
        offences += emit(
            flips,
            stem="tableS08b_feasibility_flips",
            out_dir=OUT,
            caption=(
                "Cells where the preferred platform differs between performance conditional on "
                "feasibility and the feasibility-adjusted decision convention, under which an "
                "infeasible mission yields no information."
            ),
        )

    # --- S9: equivalence sensitivity ---------------------------------------
    equivalence = _read("equivalence_threshold")
    if equivalence is not None:
        offences += emit(
            equivalence,
            stem="tableS09_equivalence_sensitivity",
            out_dir=OUT,
            caption=(
                "Preference counts reclassified across the tolerance grid. The tolerance is an "
                "effect-size band, not a test of statistical equivalence."
            ),
        )
    quantiles = _read("effect_size_quantiles")
    if quantiles is not None:
        offences += emit(
            quantiles,
            stem="tableS09b_effect_sizes",
            out_dir=OUT,
            caption="Distribution of absolute paired differences, by analysis and metric.",
        )

    # --- S10: quality control and provenance -------------------------------
    qc_lines = (ANALYSIS / "quality_control.md").read_text(encoding="utf-8").splitlines()
    rows = [
        {"check": parts[1].strip(), "result": parts[2].strip(), "detail": parts[3].strip()}
        for line in qc_lines
        if line.startswith("|")
        and (parts := line.split("|"))
        and len(parts) >= 5
        and parts[2].strip() in {"PASS", "FAIL"}
    ]
    offences += emit(
        pd.DataFrame(rows),
        stem="tableS10_quality_control",
        out_dir=OUT,
        apply_labels=False,
        max_rows=45,
        caption=(
            "Every quality-control check run against the realized replication tables, with its "
            "result. Checks verify that each swept parameter reached the observation model, "
            "that platforms were never pooled, and that failures and infeasibility stayed "
            "distinct."
        ),
    )

    # --- S11 / S12: the two mechanism and robustness arms -------------------
    split = _read("disturbance_mechanism_split")
    if split is not None:
        offences += emit(
            split,
            stem="tableS11_disturbance_mechanisms",
            out_dir=OUT,
            caption=(
                "Acoustic masking against behavioural disturbance, by platform. The "
                "masking-only column is the programme's baseline with platform self-noise "
                "live and behavioural suppression inert, not an undisturbed control: "
                "switching disturbance off entirely would also silence the platform's own "
                "noise. The suppression amplitude is an exploratory value, not calibrated."
            ),
        )
    changes = _read("propagation_preference_changes")
    if changes is not None:
        offences += emit(
            changes,
            stem="tableS12_propagation_robustness",
            out_dir=OUT,
            caption=(
                "Preferred platform under the midpoint and path-integrated vegetation-path "
                "formulations at matched attenuation coefficients. A structural swap rather "
                "than a coefficient perturbation; the two formulations coincide on "
                "homogeneous canopy and diverge as cover becomes spatially structured."
            ),
        )

    pd.DataFrame(label_map_rows()).to_csv(ANALYSIS / "label_map.csv", index=False)
    print(f"  wrote {(ANALYSIS / 'label_map.csv').relative_to(REPO)}")

    if offences:
        print(f"\n{len(offences)} internal-name offence(s):")
        for offence in offences[:20]:
            print(f"  {offence}")
        return 1
    print("\ninternal-name guard: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

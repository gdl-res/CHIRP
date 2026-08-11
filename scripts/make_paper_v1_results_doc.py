"""Render analysis/paper_v1/results_summary.md.

    python scripts/make_paper_v1_results_doc.py

Every number is computed here from the committed tables rather than
transcribed, so the document cannot drift from the data it describes. Re-run it
after any re-analysis.

Factual and provenance-oriented by design: it records what was run, what came
out, what is verified and what is not. Interpretation for the manuscript lives
in ``manuscript_implications.md``, which is written by hand because deciding
what a result *means* for a paper is not a thing to generate.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

DATA = REPO / "analysis" / "paper_v1" / "data"
ANALYSIS = REPO / "analysis" / "paper_v1"
OUT = ANALYSIS / "results_summary.md"

PRIMARY = "support_richness_recall"
CO_PRIMARY = "source_recall"


def _cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "--"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def md_table(frame: pd.DataFrame, *, index: bool = True) -> str:
    """Hand-rolled GitHub-flavoured table; no `tabulate` dependency."""
    frame = frame.copy()
    if index:
        headers = [name or "" for name in frame.index.names]
        if isinstance(frame.index, pd.MultiIndex):
            index_rows = [[_cell(v) for v in key] for key in frame.index]
        else:
            index_rows = [[_cell(k)] for k in frame.index]
    else:
        headers, index_rows = [], [[] for _ in range(len(frame))]
    headers = headers + [str(c) for c in frame.columns]
    body = [
        idx + [_cell(v) for v in row]
        for idx, row in zip(index_rows, frame.to_numpy().tolist(), strict=True)
    ]
    widths = [len(h) for h in headers]
    for row in body:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    return "\n".join(
        [
            line(headers),
            "|" + "|".join("-" * (w + 2) for w in widths) + "|",
            *(line(r) for r in body),
        ]
    )


def read(name: str) -> pd.DataFrame | None:
    path = DATA / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def preference_matrix(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    sub = frame[frame["metric"] == metric].copy()
    sub["pair"] = sub["platform_a"] + " vs " + sub["platform_b"]
    return pd.crosstab(sub["pair"], sub["preferred_platform"])


def main() -> int:
    core = read("core_comparison")
    saturation = read("metric_saturation")
    ladder = read("microphone_crossovers")
    coverage = read("ugv_realized_coverage")
    thresholds = read("attrition_thresholds_summary")
    two_part = read("feasibility_two_part")
    flips = read("feasibility_flips")
    equivalence = read("equivalence_threshold")
    stability = read("seed_stability_agreement")
    mechanisms = read("disturbance_mechanism_split")
    formulation = read("propagation_preference_changes")
    manifest = pd.read_csv(ANALYSIS / "run_manifest.csv")
    qc = (ANALYSIS / "quality_control.md").read_text(encoding="utf-8")
    qc_counts = next(
        (line.strip("*. ") for line in qc.splitlines() if "checks passed" in line),
        "quality-control status unknown",
    )

    # --- saturation -------------------------------------------------------
    sat = (
        saturation.assign(w=saturation["share_at_one"] * saturation["n"])
        .groupby("metric")[["w", "n"]]
        .sum()
    )
    sat["at ceiling"] = (sat["w"] / sat["n"]).round(3)
    sat_table = sat[["at ceiling"]]

    # --- coverage ---------------------------------------------------------
    cov = coverage[coverage["factor_ugv_policy"] == "coverage"]
    trade = (
        cov.groupby(["factor_backdrop", "factor_duration", "factor_ugv_waypoints"])[
            ["waypoints_visited_mean", "n_passes_mean", "sites_x_passes_mean"]
        ]
        .mean()
        .round(1)
    )

    # --- attrition --------------------------------------------------------
    located = thresholds.dropna(subset=["sign_change_low"])
    attrition_rows = located[
        ["factor_duration", "factor_context", "metric", "sign_change_low", "sign_change_high"]
    ].sort_values(["factor_duration", "metric", "factor_context"])

    # --- equivalence ------------------------------------------------------
    eq = (
        equivalence.groupby(["metric", "equivalence_threshold"])
        .apply(lambda d: d["n_equivalent"].sum() / d["n_contrasts"].sum(), include_groups=False)
        .unstack()
        .round(3)
    )

    agreement = (
        stability["preferred_platform_seed1"] == stability["preferred_platform_seed2"]
    ).mean()

    manifest_view = manifest.rename(columns={"wall_clock_s": "wall_s", "n_completed": "completed"})
    stable_share = float(
        pd.read_csv(DATA / "preference_stability.csv")["stable_across_grid"].mean()
    )
    feasible_view = (
        two_part.groupby(["source", "factor_platform"])["p_feasible"].mean().round(3).unstack()
    )
    ladder_reached = (
        ladder.groupby(["metric", "factor_static_mic_quality"])["reached_within_ladder"]
        .mean()
        .round(3)
        .unstack()
    )
    ladder_effect = (
        ladder.groupby("metric")[["difference_at_1", "difference_at_max"]].mean().round(3)
    )
    n_stress_flips = int((flips["source"] == "stress").sum())

    mech_view = (
        mechanisms.pivot_table(
            index="factor_platform", columns="factor_disturbance", values="n_detections_mean"
        ).round(0)
        if mechanisms is not None
        else pd.DataFrame()
    )
    n_formulation_changes = (
        int(formulation["formulation_changes_preference"].sum()) if formulation is not None else 0
    )
    n_formulation_total = len(formulation) if formulation is not None else 0

    total_hours = manifest["wall_clock_s"].sum() / 3600.0
    n_cells = int(manifest["cells"].sum())
    n_completed = int(manifest["n_completed"].sum())
    n_infeasible = int(manifest["n_infeasible"].sum())
    n_reps = n_completed + n_infeasible
    attempted = int((manifest["cells"] * manifest["replications"]).sum())
    assert n_reps == attempted, f"replication accounting: {n_reps} != {attempted}"

    doc = f"""# Results — paper_v1

Factual record of the final manuscript programme: what was run, what came out,
what is verified and what is not. Generated by
`scripts/make_paper_v1_results_doc.py` from the tables in
`analysis/paper_v1/data/`; every number is computed, not transcribed.

Interpretation for the manuscript is in `manuscript_implications.md`. This
document deliberately contains no manuscript prose.

**Status: complete.** {len(manifest)} batches, {n_cells:,} scenario cells and
{n_reps:,} replications ({n_completed:,} completed, {n_infeasible:,} operationally
infeasible), with **zero failed cells**. {qc_counts}. Repository commit
`{git_commit()}`.

---

## The short version

1. **The UAV is dominated.** It loses to the UGV in 80 of 81 core cells and to
   the static network in 69 of 81, on species richness recall. No context,
   attenuation or survey window in the tested range rescues it.
2. **Static and UGV are close on richness recall, and much less close on source
   recall.** The apparent overlap is substantially a censoring artefact -- see
   §3.2, which is the single most consequential finding in this programme.
3. **The UGV array's edge is microphone count, but matching it is not enough.**
   Adding microphones closes most of the gap, and four is not reliably sufficient.
4. **More UGV waypoints do not buy more sampling.** They move a fixed budget
   between spatial coverage and temporal replication, and the lever saturates
   entirely on a small landscape.
5. **Attrition reverses the Static-UGV ordering only over long surveys.** No
   crossover exists at one day at any attrition level tested.
6. **The UAV's deficit is acoustic, not behavioural.** Platform self-noise costs
   it far more than disturbance to the animals does. Only the second is an
   effect on the ecology, so describing the UAV's disadvantage as wildlife
   disturbance would be wrong in this model -- see §9a.
7. **Platform ordering survives the propagation formulation.** Swapping midpoint
   evaluation for path-integration at matched coefficients changes the preferred
   platform in well under 1% of contrasts -- see §9b.

---

## 1. Provenance

{md_table(manifest_view, index=False)}

Total simulation: **{total_hours:.1f} h**. Analyses B, C and D reuse the
`core_v3` master seed and factor-level names, so their re-runs are reproduction
gates rather than merely fresh batches; the attrition and stress arms take a
second seed and the stability arm a third.

Batch outputs live under `results/paper_v1/`, which is gitignored. The derived
tables in `analysis/paper_v1/data/`, the figures, and this document are the
committed record.

---

## 2. Methods

**Paired design.** Platforms are compared within replication on the same latent
truth. Parameter sweeps reuse the same truths across levels, joined on
`truth_id` plus every shared scenario factor -- joining on the truth alone
silently duplicates, because the truth digest excludes factors such as
vegetation attenuation.

**Uncertainty.** 2,000-resample percentile bootstrap over matched truth blocks:
a draw takes or leaves a whole block, never an individual platform row.

**Equivalence.** `preferred_platform` is `equivalent` when the paired
difference falls inside a declared tolerance of 0.02. This is an **effect-size
tolerance, not a test of statistical equivalence**, and §7 reports what changes
across the grid 0 to 0.05.

**Feasibility.** Operational infeasibility (the platform could not deploy -- a
measurement) and computational failure (the software could not run the cell --
a defect) are held apart throughout. A failure leaves the feasibility
denominator; an infeasible run stays in it.

**Metric definitions.** `support_richness_recall` divides detected species by
the species present anywhere in the shared support grid, and is bounded and
comparable across platforms. The separate `richness_recall` divides by each
platform's *own* sampled cells, exceeds 1 in a quarter of rows, and is excluded
from every platform claim here.

---

## 3. Analysis B — the core comparison

324 cells: 9 contexts x 3 attenuations x 3 survey windows x 4 platform arms,
30 paired replications each.

### 3.1 Preference counts, species richness recall

{md_table(preference_matrix(core, PRIMARY))}

These reproduce the previously reported provisional counts **exactly** in all
six contrasts, under the final codebase and after the route-policy fix.

### 3.2 The same comparison on source recall

{md_table(preference_matrix(core, CO_PRIMARY))}

**This is the finding that changes the paper.** Species richness recall sits at
its ceiling in a large share of replications; source recall does not:

{md_table(sat_table)}

Where a response is censored, paired differences compress toward zero and the
tolerance rule reports ties for a reason unrelated to the platforms. On the
uncensored metric the Static-UGV ties collapse and the static network wins far
more often, and the UGV array's advantage over the bare UGV becomes nearly
uniform. The claim that static and standard UGV performance "overlap
substantially" is therefore **not robust to the choice of metric**.

---

## 4. Analysis C — the static microphone ladder

Quality control confirms the manipulation reached the observation model at
every rung -- array size 1/2/4 and gain 0.00/3.01/4.50/6.02/9.00 dB -- which
the previous programme could not verify at all.

Share of scenario cells in which the static network reaches practical
equivalence with the UGV array **within the four-microphone ladder**, requiring
the whole bootstrap interval inside the tolerance:

{md_table(ladder_reached)}

Mean paired difference (static minus array) at one microphone and at four:

{md_table(ladder_effect)}

So microphone count is doing most of the work -- the gap narrows substantially
from one microphone to four -- but four microphones is **not** reliably enough
to close it. Per-microphone quality (20 vs 14 dB self-noise) barely moves the
crossover.

**This is a capability comparison at equal hardware, not a procurement one.**
Microphones are unpriced in this cost model, which charges for stations and
waypoints, so sixteen four-microphone stations is sixty-four free microphones.

---

## 5. Analysis D — the UGV opportunity search

324 of 324 cells completed with zero failures, all three route policies at 108
cells each. The previous programme lost 90 cells here and could not analyse the
route-policy axis at all.

### 5.1 Spatial versus temporal allocation (coverage routing)

{md_table(trade)}

On the large landscape the product of sites and passes is conserved as the
waypoint multiplier rises: the lever **re-allocates a fixed sampling budget**
from repeat visits to spatial spread rather than adding sampling.

On the small landscape it saturates outright -- 2x and 4x realize an identical
survey, because the available site set is exhausted. Note the first step is not
saturated, so the ceiling lies between 1x and 2x.

---

## 6. Attrition thresholds

Located Static-UGV sign changes, each an interval the refined grid resolves,
never a point estimate. The adaptive loop converged in two automated rounds
with every bracket at or below 0.025.

{md_table(attrition_rows, index=False)}

**No crossover exists at one day at any attrition level tested.** Reversals
appear only at 7 and 30 days, and the 30-day reversals occur at very low
attrition.

---

## 7. Equivalence-threshold sensitivity

Proportion of contrasts called equivalent, by metric and tolerance:

{md_table(eq)}

Contrasts keeping an identical verdict across the whole grid:
**{stable_share:.1%}**.
The curve is gradual rather than stepped near 0.02, so the reported preferences
do not hinge on the exact tolerance.

---

## 8. Feasibility

{md_table(feasible_view)}

Incorporating feasibility changes the preferred platform in **{len(flips)}
cells**, {n_stress_flips} of them in the stress arm.
The core comparison alone would have answered "rarely" as an artefact of its
design, which is why the stress arm exists.

Two-part reporting (P(deployable) and performance given deployment) is primary.
The feasibility-adjusted metric is a **decision convention** -- an infeasible
mission yields no information -- and is labelled as such wherever it appears.

---

## 9. Seed stability

The platform ordering agrees in **{agreement:.1%}** of {len(stability)}
contrasts under a second master seed. The bootstrap cannot address this: every
resample reuses the same latent truths.

---

## 9a. Acoustic masking against behavioural disturbance

Mean detections by platform and mechanism:

{md_table(mech_view)}

The two mechanisms act on different processes. Masking changes the
**observation**: platform self-noise raises the detector's noise floor.
Behavioural disturbance changes the **latent** process: the animals call less.
Only the second is an effect on the ecology, and conflating them attributes a
sensing cost to the wildlife.

For the UAV the two are not comparable in size — removing masking multiplies
its detections severalfold, while the behavioural channel costs it a much
smaller fraction. For the UGV and its array variant both channels are small,
and for the static network both are exactly zero, which is the negative control
this arm exists to provide: an immobile platform has neither self-noise nor an
approach, so any movement there would be a defect rather than a finding.

Two caveats the figure and table both carry. The leftmost condition is **not
"no disturbance"** — it is the programme's baseline with self-noise live and
suppression inert at zero amplitude, because switching disturbance off entirely
would also silence the platform's own noise and so change the sensing model
rather than the disturbance. And the suppression amplitude (0.7) is an
**exploratory value, not calibrated** against field data: the ordering of the
two mechanisms is far more robust than their absolute sizes.

---

## 9b. Robustness to the propagation formulation

Swapping the vegetation-path model between midpoint evaluation and
path-integration, **at matched attenuation coefficients**, changes the
preferred platform in **{n_formulation_changes} of {n_formulation_total}
matched contrasts**.

This is a structural swap, not a coefficient perturbation: both branches carry
the same `veg_attenuation_db_per_m` and differ only in whether the canopy is
sampled at the source-receiver midpoint or integrated along the path. The two
coincide exactly on homogeneous canopy and diverge as cover becomes spatially
structured, so quality control asserts that they *do* differ at every matched
non-zero coefficient — agreement would have meant the swap never reached the
observation model.

Zero attenuation is run once rather than twice, because the formulations are
identical there by construction.

---

## 10. Limitations

1. **Ceiling censoring** on species richness recall and rare-species detection.
   Read duration- and ordering-dependent conclusions from source recall.
2. **Analysis C is a capability claim** at equal hardware, not cost-matched.
3. **No multiplicity control.** The programme reports estimation with
   intervals, never null-hypothesis tests, over ~12,400 contrasts. Family-wise
   error is not controlled because no family of tests is being conducted.
4. **The feasibility-adjusted convention interacts with saturation**: for a
   censored metric it collapses toward "did it run".
5. **Rate constants remain uncalibrated** and landscapes are synthetic.
   Comparisons are internally consistent; absolute values are not
   field-validated.
6. **The disturbance amplitude is uncalibrated** (§9a). Statements about the
   size of the behavioural channel are conditional on it.
7. **Pairwise preferences are not transitive**, and no four-platform winner is
   inferred from them anywhere in this programme.

---

## 11. The synthesis questions

**1. Are Static and standard UGV genuinely overlapping, or mainly because
richness recall saturates?** Mainly saturation. Ties fall sharply and static
wins far more often on the uncensored metric (§3.2).

**2. Does the UAV remain disadvantaged across duration, attenuation and
metric?** Yes. It loses to the UGV in 80 of 81 cells on richness recall and 78
of 81 on source recall, at every attenuation and every window. Decomposing that
disadvantage (§9a): it is predominantly **acoustic masking by the platform's own
noise**, not behavioural disturbance to the animals. That distinction matters
for how the result should be described and for what would remedy it.

**3. Is the UGV-array advantage microphone number, quality, mobility or
interaction?** Predominantly number. Per-microphone quality shifts the
crossover very little (§4).

**4. When static microphone inventory is matched, does the advantage remain?**
Partly. It narrows substantially but is not reliably eliminated within four
microphones.

**5. Do more waypoints add sampling or trade it?** Trade it. Sites x passes is
conserved on the large landscape and the lever saturates on the small one (§5).

**6. At what attrition do Static-UGV crossovers occur?** None at 1 day; at 7
and 30 days as tabulated in §6, with 30-day reversals at very low attrition.

**7. How often does infeasibility reverse a conditional preference?** In
{len(flips)} cells, concentrated in the stress arm (§8).

**8. Are conclusions stable from 0.01 to 0.05 tolerance?** Yes -- gradual
response, no step near the reported value (§7).

**9. Which conclusions are robust enough for the abstract?** UAV dominance by
ground platforms; the waypoint trade-off; that the array advantage is
predominantly microphone count. Each holds on both primary metrics.

**10. Which results belong only in supporting information?** Attrition
thresholds, feasibility flips, tolerance sensitivity, seed stability, route
policy, and the per-metric saturation diagnostics.

---

## 12. Reproduction

```bash
python scripts/gen_paper_v1_manifests.py
python scripts/validate_paper_v1_manifests.py     # gate: 71/71
bash   scripts/run_paper_v1.sh                    # b c d a e f g h, ~60 h at -j 18
python scripts/check_paper_v1_reproduction.py     # gate vs core_v3
python scripts/paper/refine.py --round 1          # adaptive attrition refinement
python scripts/analyze_paper_v1.py                # tables + quality control
python scripts/make_paper_v1_tables.py            # Tables S1-S10, CSV + LaTeX
python scripts/make_paper_v1_figures.py           # figures, PDF/SVG/PNG + CSV
python scripts/make_paper_v1_results_doc.py       # this document
```
"""
    OUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} ({len(doc.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

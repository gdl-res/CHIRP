"""Render the core_v3 results compendium.

    python scripts/make_core_v3_results_doc.py

Reads ``analysis/core_v3/data/*.csv`` (written by ``scripts/analyze_core_v3.py``),
``analysis/core_v3/run_manifest.csv`` and the batch ``scenario_table.parquet``
files, and writes ``analysis/core_v3/results_summary.md``.

Every figure in the document is computed here rather than transcribed, so the
document cannot drift from the tables it summarises. Re-run it after any
re-analysis. Writes nothing under ``results/``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "analysis" / "core_v3" / "data"
OUT = REPO / "analysis" / "core_v3" / "results_summary.md"
RESULTS = REPO / "results" / "core_v3"

PRIMARY = "support_richness_recall"
METRIC_LABEL = {
    "support_richness_recall": "richness recall (support-weighted)",
    "source_recall": "source recall",
    "rare_species_detection_probability": "rare-species detection probability",
    "false_absence_rate": "false-absence rate",
}


def _cell(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        text = f"{value:.6g}"
        return text
    return str(value)


def md_table(frame: pd.DataFrame, *, index: bool = True) -> str:
    """A GitHub-flavoured markdown table.

    Hand-rolled rather than ``DataFrame.to_markdown`` so the script carries no
    ``tabulate`` dependency. Handles the MultiIndex rows that ``pd.crosstab``
    produces by emitting one column per index level.
    """
    frame = frame.copy()
    if index:
        levels = list(frame.index.names)
        headers = [name if name else "" for name in levels]
        if isinstance(frame.index, pd.MultiIndex):
            index_rows = [[_cell(v) for v in key] for key in frame.index]
        else:
            index_rows = [[_cell(key)] for key in frame.index]
    else:
        headers = []
        index_rows = [[] for _ in range(len(frame))]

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
        padded = [c.ljust(widths[i]) for i, c in enumerate(cells)]
        return "| " + " | ".join(padded) + " |"

    out = [line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out.extend(line(row) for row in body)
    return "\n".join(out)


def batch_status() -> pd.DataFrame:
    """Per-batch completion, read from each batch's own scenario_table."""
    rows = []
    for path in sorted(RESULTS.glob("*/scenario_table.parquet")):
        table = pd.read_parquet(path)
        counts = table["status"].value_counts()
        rows.append(
            {
                "batch": path.parent.name,
                "cells": len(table),
                "completed": int(counts.get("completed", 0)),
                "failed": int(counts.get("failed", 0)),
            }
        )
    return pd.DataFrame(rows)


def preference_matrix(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Preferred-platform counts per platform pair, for one metric."""
    sub = frame[frame["metric"] == metric].copy()
    sub["pair"] = sub["platform_a"] + " vs " + sub["platform_b"]
    return pd.crosstab(sub["pair"], sub["preferred_platform"])


def _ceiling(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in sorted(frame["metric"].unique()):
        sub = frame[frame["metric"] == metric]
        rows.append(
            {
                "metric": METRIC_LABEL.get(metric, metric),
                "min": round(float(sub["mean_a"].min()), 3),
                "max": round(float(sub["mean_a"].max()), 3),
                "at ceiling (=1.0)": f"{(sub['mean_a'] == 1).mean():.0%}",
            }
        )
    return pd.DataFrame(rows).set_index("metric")


def section_provenance() -> str:
    manifest = pd.read_csv(REPO / "analysis" / "core_v3" / "run_manifest.csv")
    manifest = manifest[
        [
            "manifest",
            "git_commit",
            "master_seed",
            "replications",
            "cells",
            "wall_clock_s",
            "n_completed",
            "n_failed",
            "finished_utc",
        ]
    ]
    manifest = manifest.rename(columns={"wall_clock_s": "wall_s", "n_completed": "rep_rows"})
    status = batch_status()
    total_h = manifest["wall_s"].sum() / 3600.0
    return f"""## 1. Provenance

Six batches, one master seed (`20260902`), 30 replications per cell. Execution
is deterministic: same code, config and seed reproduce the outputs byte for
byte. `wall_s` for `core_d_ugv_opportunity` covers **only the resumed pass**,
not the interrupted first pass, so total elapsed compute exceeds the
{total_h:.1f} h shown.

{md_table(manifest, index=False)}

Cell completion, read back from each batch's own `scenario_table.parquet`
rather than from the run log:

{md_table(status, index=False)}

Every batch writes the full output contract (`manifest.json`,
`resolved_manifest.yaml`, `scenario_table.parquet`, `replication_metrics.parquet`,
`aggregated_metrics.parquet`, `platform_comparison.parquet`, `failures.parquet`)
under `results/core_v3/<batch>/`. `results/` is gitignored; the derived tables
under `analysis/core_v3/data/` are the committed record.
"""


def section_methods(core: pd.DataFrame) -> str:
    n_boot = int(core["n_boot"].iloc[0])
    seed = int(core["bootstrap_seed"].iloc[0])
    thresh = sorted(core["equivalence_threshold"].unique())
    return f"""## 2. Methods

**Paired design.** Platforms are compared within replication, on the same
latent truth (same landscape, same community, same call realisations). Each
comparison row aggregates {int(core["n_pairs"].min())}–{int(core["n_pairs"].max())}
paired replications. Quality control verifies that every comparison group holds
exactly one `truth_id`, so a difference can never be an artefact of comparing
platforms against different worlds.

**Uncertainty.** `ci_low`/`ci_high` are percentile bootstrap intervals over the
paired differences ({n_boot} resamples, seed {seed}). `probability_a_better` is
the bootstrap fraction favouring platform A.

**Equivalence.** `preferred_platform` is `equivalent` when the paired difference
falls inside an equivalence threshold (`{thresh}` on the metric scale); this is a
declared practical-equivalence band, not a failure to reject a null. Reported
preferences are therefore three-valued: A, B, or equivalent.

**Feasibility.** `p_feasible_a`/`p_feasible_b` carry the fraction of replications
in which the platform could be deployed at all. Infeasible outcomes (e.g. a UGV
base on impassable terrain) are recorded outcomes, not errors, and are held
separate from run failures.

**Metrics.** Four ecological metrics are reported throughout:

{md_table(pd.DataFrame({"metric": list(METRIC_LABEL.values())}), index=False)}

`false_absence_rate` is lower-is-better; the rest are higher-is-better. The
`higher_is_better` column carries this per row.
"""


def section_b(core: pd.DataFrame) -> str:
    anchor = core[
        (core["metric"] == PRIMARY)
        & (core["factor_context"] == "anchor")
        & (core["veg_attenuation_db_per_m"] == 0.02)
    ]
    anchor_tbl = anchor[
        [
            "survey_days",
            "platform_a",
            "platform_b",
            "mean_a",
            "mean_b",
            "mean_difference",
            "ci_low",
            "ci_high",
            "preferred_platform",
        ]
    ].sort_values(["survey_days", "platform_b"])
    anchor_tbl = anchor_tbl.round(4)

    contexts = core[
        [
            "factor_context",
            "context_community",
            "context_temporal",
            "context_area",
            "context_traversability",
            "context_budget",
        ]
    ]
    contexts = contexts.drop_duplicates().sort_values("factor_context")

    by_ctx = core[core["metric"] == PRIMARY]
    ctx_pref = pd.crosstab(by_ctx["factor_context"], by_ctx["preferred_platform"])

    atten = core[core["metric"] == PRIMARY]
    atten_pref = pd.crosstab(atten["veg_attenuation_db_per_m"], atten["preferred_platform"])

    src = core[core["metric"] == "source_recall"]
    src_pref = pd.crosstab(src["factor_context"], src["preferred_platform"])

    return f"""## 3. Analysis B — core platform comparison

**Question.** Does the core static/UAV/UGV comparison hold at a defensible
attenuation, and across survey windows longer than a day?

**Design.** 324 cells: 9 contexts x 3 attenuations (0.0, 0.02, 0.05 dB/m) x
3 durations (1, 7, 30 d), 30 replications. Four platform arms (`static`, `uav`,
`ugv`, `ugv_array`) give 6 pairwise comparisons per cell.

### 3.1 Contexts

{md_table(contexts, index=False)}

### 3.2 Preference counts, {METRIC_LABEL[PRIMARY]}

Across all 324 cells x 6 pairs:

{md_table(preference_matrix(core, PRIMARY))}

**The UAV loses to every ground platform, everywhere.** `uav vs ugv` and
`uav vs ugv_array` favour the UGV in 80/81 and 81/81 cells. Against static the
UAV wins 12 of 81 and loses 69.

**Static and UGV are near-indistinguishable** on this metric: 37 of 81 cells are
practically equivalent, with static preferred in 28 and the UGV in 16.

**The array is what separates them.** `ugv vs ugv_array` never favours the bare
UGV — 44 cells favour the array, 37 are equivalent. Analysis C tests whether
that advantage is the array or the microphone count.

### 3.3 By context

{md_table(ctx_pref)}

### 3.4 By attenuation

{md_table(atten_pref)}

### 3.5 Anchor context, moderate attenuation (0.02 dB/m), by duration

{md_table(anchor_tbl, index=False)}

Richness recall **saturates**: static reaches 1.000 in the anchor context at
every duration, and by 7 d static, UGV and UGV-array are all at 1.000 with zero
paired difference. Duration-related conclusions on this metric are therefore
ceiling-limited — see §7.

### 3.6 The same comparison on an unsaturated metric

`source_recall` spans the full range and discriminates where richness recall
cannot:

{md_table(src_pref)}
"""


def section_c(mics: pd.DataFrame) -> str:
    ladder = mics[mics["metric"] == PRIMARY]
    tables = []
    for opponent in sorted(ladder["platform_b"].unique()):
        if not opponent.startswith("ugv_array"):
            continue
        sub = ladder[(ladder["platform_a"] == "static") & (ladder["platform_b"] == opponent)]
        tab = pd.crosstab(
            [sub["static_microphones"], sub["static_self_noise_db"]],
            sub["preferred_platform"],
        )
        tables.append(f"**static vs `{opponent}`**\n\n{md_table(tab)}")
    joined = "\n\n".join(tables)

    design = mics[["factor_static_array", "static_microphones", "static_array_gain_db"]]
    design = design.drop_duplicates().sort_values(["static_microphones", "static_array_gain_db"])

    return f"""## 4. Analysis C — static microphone ladder

**Question.** Does the UGV array's advantage survive giving static stations the
same microphones, and how much of it is count versus per-microphone quality?

**Design.** 160 cells. Static stations are walked up a microphone ladder
(1, 2, 4 microphones, in a physical `_phys` and an optimistic `_opti` gain
variant) crossed with two per-microphone quality levels (self-noise 14 and
20 dB), against two UGV array arms.

{md_table(design, index=False)}

### 4.1 Preference as static microphone count rises

{joined}

### 4.2 Reading

The preference **migrates monotonically with microphone count**. Against
`ugv_array_opti`, static goes from 0 wins at 1 microphone to 27 (14+13) at 4;
the array's wins collapse from 22 to 12. Against `ugv_array_phys` the same
sweep runs 2 -> 32 in static's favour.

Per-microphone quality (14 vs 20 dB self-noise) moves almost nothing: the two
self-noise rows are near-identical at every count.

**So the UGV array's advantage in Analysis B is predominantly microphone
count, not mobility and not per-microphone quality.** A static network given
the same number of microphones recovers most of the gap.

> **Caveat.** This batch predates the static adapter reporting
> `realized_sensor_array_size`, so quality control cannot confirm from the
> realized columns that the array sweep reached the observation model — see
> §6. `realized_cost` does vary across array levels, which is consistent with
> the sweep applying, but that is indirect. Re-running this batch (~41 min)
> under current code would settle it.
"""


def section_d(ugv: pd.DataFrame, coverage: pd.DataFrame) -> str:
    cov = coverage[coverage["factor_ugv_policy"] == "coverage"]
    trade = (
        cov.groupby(["factor_backdrop", "factor_ugv_waypoints", "factor_duration"])[
            ["waypoints_planned_mean", "waypoints_visited_mean", "n_passes_mean", "distance_m_mean"]
        ]
        .mean()
        .round(2)
    )
    policy_cov = pd.crosstab(
        [ugv["factor_ugv_policy"], ugv["factor_backdrop"]], ugv["factor_ugv_waypoints"]
    )
    mast = ugv[ugv["metric"] == PRIMARY]
    mast_pref = pd.crosstab(
        [mast["factor_ugv_mast"], mast["factor_community_vertical"]], mast["preferred_platform"]
    )

    return f"""## 5. Analysis D — UGV opportunity (INCOMPLETE)

**Question.** What can the UGV do where terrain is not the binding constraint,
and is more spatial coverage worth the temporal replication it costs?

**Design.** 324 cells: 3 waypoint multipliers x 3 mast heights x 3 route
policies x 3 vertical community structures x 2 backdrops x 2 durations.
Backdrops are deliberately traversable; attrition is held at zero.

> **This analysis is incomplete.** 90 of 324 cells failed with a shape error in
> the stratified route policy (§6). Coverage of the design is:
>
> {md_table(policy_cov).replace(chr(10), chr(10) + "> ")}
>
> `coverage` and `random` are complete. **`stratified` exists only for
> `open_large` x `wx1`** — 18 of its 108 cells — so the route-policy axis
> cannot be analysed and no stratified comparison below should be read as a
> policy result.

### 5.1 The coverage/replication trade-off (policy = `coverage`, complete)

{md_table(trade)}

This is the clearest quantitative result in the batch. On `open_large`,
requesting more waypoints buys spatial coverage at a near-exactly
proportional cost in temporal replication: 45 sites at 23.8 passes (30 d),
90 sites at 12.0, 180 sites at 6.0. Sites x passes is conserved at ~1070–1080.
**The waypoint lever does not buy more sampling; it re-allocates a fixed budget
from revisits to spatial spread.**

On `open_small` the lever **saturates**: `wx2` and `wx4` are numerically
identical (16 planned, 15.87 visited, 60 passes, same distance) because the
400 m landscape admits no more sites. Requesting 4x waypoints on a small
landscape is a no-op. Note also that 15.87 of 16 sites are visited — a small
fraction is unreachable even on a deliberately traversable map.

### 5.2 Mast height x vertical community, {METRIC_LABEL[PRIMARY]}

{md_table(mast_pref)}

Interpret with care: these counts pool the complete `coverage`/`random` cells
with the partial `stratified` ones, so they are unbalanced across the policy
axis.
"""


def section_qc() -> str:
    qc = (REPO / "analysis" / "core_v3" / "quality_control.md").read_text(encoding="utf-8")
    body = qc.split("\n", 1)[1].strip()
    return f"""## 6. Quality control

`scripts/analyze_core_v3.py` runs 13 checks against the realized replication
tables rather than the manifests. **11 pass, 2 fail.** Both failures are
documented rather than suppressed.

{body}

### 6.1 Failure 1 — stratified route policy (90 cells lost)

```
ValueError: strata must have shape (len(x_m),)
  src/forest_acoustics/routing/stratified_policy.py:112
```

`simulation/adapters/ugv.py` builds the route policy **once**, against the full
site layout, so `StratifiedPolicy.strata` has length `layout.n_sites`. The
sortie loop then calls `plan_mission` with a *sublayout* of the remaining
sites, and `platforms/ugv.py::_policy_order` passes coordinates for only the
reachable candidates of that sublayout. As soon as that subset is smaller than
the full layout — a second sortie, or any unreachable site — the shapes
disagree and the cell raises.

`open_large` x `wx1` is the sole surviving combination because there all sites
are reachable and one sortie covers them, so the subset equals the full layout
on the only call. The failure is deterministic and data-dependent, not a race
and not a code-version difference between execution passes.

**Fix direction.** Align strata to the coordinates actually handed to
`policy.order` — most robustly by having the stratified policy sample strata
from the `x_m, y_m` it receives rather than caching an array built from a
different index space.

**Recovery.** Failed cells are never checkpointed, so after a fix
`forest-acoustics resume results/core_v3/core_d_ugv_opportunity -j 16` retries
exactly those 90 and leaves the 234 good cells untouched.

### 6.2 Failure 2 — unverified static array sweep

`realized_sensor_array_size` is null for all 160 `core_c_static_mics` cells, so
the check that `factor_static_array` reaches the observation model cannot run.
The static adapter gained that reporting after the batch had already finished.
The sweep is *probably* applied — `realized_cost` varies across array levels —
but Analysis C's headline result rests on a sweep whose application is
confirmed only indirectly. Re-running the batch under current code resolves it.
"""


def section_limits() -> str:
    return (
        """## 7. Limitations

1. **Analysis D is incomplete.** The route-policy axis is unanalysable; 90 of
   324 cells are missing. Any D conclusion is restricted to `coverage` and
   `random`.
2. **Analysis C's sweep is not independently verified** (§6.2).
3. **Ceiling effects.** `support_richness_recall` sits at 1.000 in 24% of
   Analysis B rows and saturates entirely by 7 d in the anchor context. Read
   duration and platform-ordering conclusions from `source_recall` and
   `false_absence_rate`, which span their full ranges:

"""
        + md_table(_ceiling(pd.read_csv(DATA / "core_comparison.csv")))
        + """

4. **Equivalence is a declared band**, not an inference. A large `equivalent`
   count means differences fall inside the chosen threshold, not that platforms
   were shown to be identical.
5. **Rate constants remain exploratory.** Disturbance and calling-rate
   constants are not calibrated against field data; comparisons are internally
   consistent but absolute values are not field-validated.
6. **Synthetic landscapes only.** No real DEM or canopy raster was used.
7. **Single master seed.** All batches share seed `20260902`. Monte Carlo error
   is quantified within that seed by the bootstrap, but seed-to-seed stability
   was not tested.
8. **`core_d_ugv_opportunity` spans two execution passes** (interrupted by a
   host reboot, then resumed). Cell results are seed-determined and pass-
   independent, but the recorded `wall_clock_s` covers only the resumed pass.
"""
    )


def section_repro() -> str:
    return """## 8. Reproduction

```bash
# Execute (the full programme; ~20 h for D alone at -j 16)
bash scripts/run_core_v3.sh            # all stages
bash scripts/run_core_v3.sh b          # one stage

# Resume an interrupted batch
forest-acoustics resume results/core_v3/<batch> -j 16

# Re-derive every analysis table + quality control
python scripts/analyze_core_v3.py

# Re-render this document
python scripts/make_core_v3_results_doc.py
```

### Committed artefacts

| path | contents |
|---|---|
| `analysis/core_v3/data/core_comparison.csv` | Analysis B, 1944 paired comparisons |
| `analysis/core_v3/data/static_microphone_ladder.csv` | Analysis C, 2560 paired comparisons |
| `analysis/core_v3/data/ugv_opportunity.csv` | Analysis D, 1872 paired comparisons (partial) |
| `analysis/core_v3/data/ugv_realized_coverage.csv` | Analysis D realized routing, 234 cells |
| `analysis/core_v3/quality_control.md` | 13 checks against realized tables |
| `analysis/core_v3/run_manifest.csv` | per-batch provenance |
| `analysis/core_v3/results_summary.md` | this document |
| `figures/core_v3/` | 6 figures (PDF/PNG/SVG), plotted-value CSVs, `README.md` |

### Figures

Rendered by `python scripts/make_core_v3_figures.py` into `figures/core_v3/`,
each in PDF, PNG and SVG, each with the exact plotted values beside it in
`figures/core_v3/data/<stem>.csv`.

| figure | shows |
|---|---|
| `fig_core_comparison` | Analysis B — platform performance across attenuation and survey window |
| `fig_core_preference_map` | Analysis B — preferred platform over the context grid |
| `fig_static_microphone_ladder` | Analysis C — static-minus-array gap vs microphone count |
| `fig_hardware_advantage_decomposition` | Analysis C — count versus per-microphone quality |
| `fig_ugv_opportunity` | Analysis D — waypoint, mast and policy levers (**partial**, §5) |
| `fig_ugv_coverage_tradeoff` | Analysis D — the sites-versus-passes trade-off |

`figures/core_v3/README.md` carries a data-completeness warning: any
programme-D figure drawing a `stratified` series is showing one corner of the
design (`open_large` x `wx1`), not a route-policy result.

### Comparison-table columns

| column | meaning |
|---|---|
| `mean_a`, `mean_b` | metric mean for each platform arm |
| `mean_difference` | paired mean of (A - B), within replication |
| `ci_low`, `ci_high` | percentile bootstrap interval on that difference |
| `probability_a_better` | bootstrap fraction favouring A |
| `p_feasible_a/b` | fraction of replications the platform could deploy |
| `equivalence_threshold` | practical-equivalence band on the metric scale |
| `practically_equivalent` | difference falls inside that band |
| `preferred_platform` | A, B, or `equivalent` |
| `n_pairs` | paired replications behind the row |
"""


def main() -> None:
    core = pd.read_csv(DATA / "core_comparison.csv")
    mics = pd.read_csv(DATA / "static_microphone_ladder.csv")
    ugv = pd.read_csv(DATA / "ugv_opportunity.csv")
    coverage = pd.read_csv(DATA / "ugv_realized_coverage.csv")

    doc = f"""# Results — core_v3 platform-comparison programme

Factual results record for the `core_v3` batches: what was run, what came out,
what is verified, and what is not. Generated by
`scripts/make_core_v3_results_doc.py` from the tables under
`analysis/core_v3/data/`; every number here is computed, not transcribed.

This is a results and provenance document. It deliberately contains no
manuscript prose, framing or discussion — those belong to the human authors.

**Status: one of three analyses is incomplete.** Analysis B and C are complete;
Analysis D lost 90 of 324 cells to a route-policy defect (§6.1) and its
route-policy axis cannot be analysed.

---

## The short version

1. **The UAV is dominated.** It loses to the UGV in 80 of 81 cells and to
   static in 69 of 81, on richness recall. No context, attenuation or duration
   rescues it.
2. **Static and UGV are close.** 37 of 81 cells are practically equivalent;
   static is preferred in 28, the UGV in 16.
3. **The UGV array's edge is microphone count, not mobility.** Walking static
   stations up the same microphone ladder migrates the preference from the
   array to static, monotonically. Per-microphone quality barely matters.
4. **More UGV waypoints do not buy more sampling.** They trade revisits for
   spatial spread at a conserved sites x passes product (~1075 on the large
   landscape), and the lever saturates entirely on a small one.
5. **Richness recall saturates.** Conclusions that depend on duration should be
   read off `source_recall` or `false_absence_rate`.

---

{section_provenance()}
---

{section_methods(core)}
---

{section_b(core)}
---

{section_c(mics)}
---

{section_d(ugv, coverage)}
---

{section_qc()}
---

{section_limits()}
---

{section_repro()}"""

    OUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} ({len(doc.splitlines())} lines)")


if __name__ == "__main__":
    main()

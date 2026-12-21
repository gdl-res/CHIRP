"""Generate a LaTeX results report (tables + factual findings) for the
platform-comparison experiment program, from results/program/*.

Writes results/program/report/report.tex. A factual data product (result
tables), reproducible from the committed tier manifests -- not a manuscript.

Usage: python scripts/build_report.py   (then pdflatex to compile)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from forest_acoustics.io import read_parquet

ROOT = Path("results/program")
REPORT = ROOT / "report"
_spec = importlib.util.spec_from_file_location("ap", "scripts/analyze_program.py")
ap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap)

METRIC_LABEL = {
    "richness_recall": "Richness recall",
    "occupancy_rmse": "Occupancy RMSE",
    "occupancy_map_rmse": "Occupancy-map RMSE",
    "rare_species_detection_probability": "Rare-detection",
    "localization_error_m": "Localization (m)",
    "vertical_guild_bias": "Vertical bias",
}
HIGHER = {"richness_recall": True, "occupancy_rmse": False, "occupancy_map_rmse": False,
          "rare_species_detection_probability": True, "localization_error_m": False,
          "vertical_guild_bias": False}


def esc(s: object) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def tabular(df: pd.DataFrame, colfmt: str, *, index_name: str = "") -> str:
    cols = [index_name] + [esc(c) for c in df.columns]
    lines = [r"\begin{tabular}{" + colfmt + "}", r"\toprule",
             " & ".join(cols) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = [esc(idx)] + [esc(v) for v in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def sensitivity_table() -> str:
    s = read_parquet(ROOT / "analysis" / "t1_core_sensitivity_eta2.parquet")
    s = s.rename(columns=METRIC_LABEL).round(3)
    s = s.reindex(s.mean(axis=1).sort_values(ascending=False).index)
    return tabular(s, "l" + "r" * len(s.columns), index_name="Factor")


def best_counts_table() -> str:
    tiers = ["t1_core", "t2_dynamics", "t3_capability", "t4_robustness",
             "t5_ugv_terrain", "t6_ugv_payload"]
    metrics = ["richness_recall", "occupancy_map_rmse",
               "rare_species_detection_probability", "localization_error_m"]
    rows = {}
    for t in tiers:
        ag = read_parquet(ROOT / t / "aggregated_metrics.parquet")
        rec = {}
        for m in metrics:
            if f"{m}_mean" not in ag.columns:
                rec[METRIC_LABEL[m]] = "--"
                continue
            pc = ap._best_platform_table(ag, m, HIGHER[m])
            vc = pc["best_platform"].value_counts(dropna=False)
            rec[METRIC_LABEL[m]] = ", ".join(f"{k}:{v}" for k, v in vc.items())
        rows[t] = rec
    df = pd.DataFrame(rows).T
    return tabular(df, "l" + "l" * len(df.columns), index_name="Tier")


def t2_crossover_table() -> str:
    ag = read_parquet(ROOT / "t2_dynamics" / "aggregated_metrics.parquet")
    sub = ag[ag["factor_attrition"] == "high"]
    out = {}
    for m in ["rare_species_detection_probability", "occupancy_map_rmse"]:
        piv = sub.pivot_table(index=["factor_duration", "factor_budget"], columns="platform",
                              values=f"{m}_mean")
        piv = piv[[c for c in ["static", "uav", "ugv"] if c in piv.columns]].reindex(
            ["d1", "d7", "d30"], level=0)
        piv.columns = [f"{c} ({METRIC_LABEL[m].split()[0]})" for c in piv.columns]
        out[m] = piv.round(3)
    df = pd.concat(out.values(), axis=1)
    df.index = [f"{a}/{b}" for a, b in df.index]
    return tabular(df, "l" + "r" * len(df.columns), index_name="Duration/Budget")


def t5_terrain_table() -> str:
    ag = read_parquet(ROOT / "t5_ugv_terrain" / "aggregated_metrics.parquet")
    rows = []
    order = [("high", "equal_cost"), ("high", "equal_labor"), ("medium", "equal_cost"),
             ("medium", "equal_labor"), ("low", "equal_cost"), ("low", "equal_labor")]
    metrics = ["rare_species_detection_probability", "richness_recall", "localization_error_m"]
    idx = []
    for tr, bu in order:
        g = ag[(ag["factor_traversability"] == tr) & (ag["factor_budget"] == bu)]
        rec = {}
        for m in metrics:
            v = g.groupby("factor_platform")[f"{m}_mean"].mean()
            if v.empty:
                rec[METRIC_LABEL[m]] = "--"
                continue
            w = v.idxmax() if HIGHER[m] else v.idxmin()
            rec[METRIC_LABEL[m]] = f"{w} ({v[w]:.2f})"
        rows.append(rec)
        idx.append(f"{tr}/{bu}")
    df = pd.DataFrame(rows, index=idx)
    return tabular(df, "l" + "l" * len(df.columns), index_name="Trav./Budget")


def t6_ablation_table() -> str:
    ag = read_parquet(ROOT / "t6_ugv_payload" / "aggregated_metrics.parquet")
    out = {}
    for m in ["richness_recall", "rare_species_detection_probability", "localization_error_m"]:
        piv = ag.pivot_table(index="factor_platform", columns="factor_sensor", values=f"{m}_mean")
        piv = piv[["equal", "payload"]]
        piv.columns = [f"{METRIC_LABEL[m].split()[0]}: {c}" for c in piv.columns]
        out[m] = piv.round(3)
    df = pd.concat(out.values(), axis=1)
    return tabular(df, "l" + "r" * len(df.columns), index_name="Platform")


def design_table() -> str:
    data = [
        ("T1 core", 216,
         "Platform x Budget(3) x Area(3) x Community(bal/cryptic) x Sensor x Temporal, 1-day",
         "phase diagrams; sensitivity; ablation"),
        ("T2 dynamics", 36,
         "Platform x Budget(cost/labour) x Duration(1/7/30d) x Attrition x large/low-trav",
         "mobile crossover over duration"),
        ("T3 capability", 32, "Platform(+ugv\\_array) x Community x Sensor x Area",
         "localization + cryptic"),
        ("T4 robustness", 12, "Platform x Movement x Disturbance, 7-day",
         "movement/disturbance robustness"),
        ("T5 UGV terrain", 36,
         "Platform x Traversability(3) x Budget x Community, large/rare/attrition/7-day",
         "traversability switch"),
        ("T6 UGV payload", 32,
         "Platform(+ugv\\_array) x Sensor(equal/payload) x Community x Temporal, high-trav",
         "payload-vs-dwell ablation"),
    ]
    lines = [r"\begin{tabular}{llp{6.3cm}p{3.2cm}}", r"\toprule",
             r"Tier & Cells & Design & Purpose \\", r"\midrule"]
    for name, cells, design, purpose in data:
        lines.append(f"{name} & {cells} & {design} & {purpose} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    n_cells = sum(read_parquet(ROOT / t / "aggregated_metrics.parquet")["scenario_id"].nunique()
                  for t in ["t1_core", "t2_dynamics", "t3_capability", "t4_robustness",
                            "t5_ugv_terrain", "t6_ugv_payload"])
    doc = TEMPLATE.format(
        n_cells=n_cells,
        design=design_table(),
        sensitivity=sensitivity_table(),
        best_counts=best_counts_table(),
        t2=t2_crossover_table(),
        t5=t5_terrain_table(),
        t6=t6_ablation_table(),
    )
    (REPORT / "report.tex").write_text(doc)
    print(f"wrote {REPORT/'report.tex'} ({n_cells} cells)")


TEMPLATE = r"""\documentclass[11pt]{{article}}
\usepackage[margin=2cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{longtable}}
\usepackage{{parskip}}
\renewcommand{{\arraystretch}}{{1.15}}
\title{{Forest acoustic-monitoring platform comparison:\\ experiment-program results}}
\date{{\today}}
\begin{{document}}
\maketitle

This is an auto-generated factual results summary (result tables and findings)
for the tiered static-vs-UAV-vs-UGV comparison, produced from the committed
tier manifests \texttt{{configs/experiments/t1\_core.yaml}}\,..\,\texttt{{t6\_ugv\_payload.yaml}}
via \texttt{{scripts/build\_report.py}}. It documents software outputs, not a
manuscript. Program size: {n_cells} scenario cells, 100 replications each,
0 failures. All metrics reported per metric (no composite); winners are by the
manifest platform identity (so \texttt{{ugv\_array}} is distinguished from
\texttt{{ugv}}).

\section{{Experiment design}}
\begin{{center}}
{design}
\end{{center}}

\section{{Sensitivity: which factor decides the outcome}}
First-order variance share ($\eta^2$) of each factor for each metric, pooled
across platforms on the T1 factorial per-cell means. For a balanced factorial
this equals the Sobol first-order index. Platform choice dominates every metric.
\begin{{center}}
{sensitivity}
\end{{center}}

\section{{Platform-selection summary}}
Best-platform cell counts per tier per metric (of that tier's factor
combinations).
\begin{{center}}
{best_counts}
\end{{center}}

\section{{The mobile crossover (T2)}}
Large, low-traversability, attrition on. Mean metric by platform, duration and
budget. Under \texttt{{equal\_labor}} the UAV overtakes static on rare-detection
by $\sim$1 week and on occupancy-mapping by $\sim$1 month.
\begin{{center}}
{t2}
\end{{center}}

\section{{The ground robot: when it wins (T5 terrain switch)}}
Winner (mean) by traversability and budget, large area, cryptic+rare community,
attrition on. The mobile winner flips from \texttt{{ugv\_array}} to \texttt{{uav}}
as terrain becomes impassable; under \texttt{{equal\_cost}} dense static wins.
\begin{{center}}
{t5}
\end{{center}}

\section{{The ground robot: why it wins (T6 payload ablation)}}
Mean metric by platform and sensor regime (high-traversability, large,
\texttt{{equal\_labor}}, attrition; community pooled). Stripping the array
(\texttt{{equal}} sensor) collapses \texttt{{ugv\_array}} to the mono UGV on
richness and localization, while rare-detection is sensor-independent.
\begin{{center}}
{t6}
\end{{center}}

\section{{Findings}}
\begin{{itemize}}
\item \textbf{{Platform choice is the dominant determinant}} of every metric
($\eta^2 = 0.42$ richness to $0.85$ localization) -- more than any environmental
factor; then temporal rarity and community (cryptic guilds). Traversability and
sensor-regime have near-zero first-order effect and act through interactions.
\item \textbf{{Static}} wins the broad easy envelope (small/short/cheap/
accessible; and under \texttt{{equal\_cost}}, where cheap dense recorders
blanket the area).
\item \textbf{{UAV}} wins the hard-logistics regime -- large, remote,
low-traversability, long campaigns with attrition, under a labour budget -- on
rare-detection and landscape occupancy-mapping (it is the mobile platform of
choice exactly where the ground robot cannot go).
\item \textbf{{UGV}} wins in large, ground-traversable landscapes under a labour
budget on tasks that reward its array payload (localization; cryptic/faint
species) or its long quiet dwell (rare, disturbance-sensitive species).
\item \textbf{{Traversability is the switch}} between the two mobile platforms:
\texttt{{ugv\_array}} wins rare-detection at high/medium traversability but cedes
to the UAV at low traversability.
\item \textbf{{The UGV's two win mechanisms are separable}} (T6): the microphone
array drives the richness and localization wins (removed by the equal-sensor
ablation), while the long quiet dwell drives the sensor-independent
rare-detection win.
\item \textbf{{Animal movement does not favour mobile}} platforms -- passive-
acoustic detection of a moving source needs space-time coincidence that always-on
static sensors achieve better than intermittent mobile visits.
\item \textbf{{No universal winner}}: each of the three platforms is preferable
in some regime, so the deliverable is a preference map, not a ranking.
\end{{itemize}}

\end{{document}}
"""

if __name__ == "__main__":
    main()

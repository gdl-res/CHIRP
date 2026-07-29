"""Analyse the tiered platform-comparison program (results/program/*).

Produces, per tier, and writes a combined ``results/program/README.md``:

* **platform-selection phase diagrams** (best platform per factor-pair cell,
  one PNG per metric x factor-pair) -> `results/program/figures/`;
* **causal-ablation tables** (2-level factorial main effects + pairwise
  interactions via `experiments.ablation.factorial_effects`) -> `analysis/`;
* **first-order sensitivity indices** (variance share eta^2 of each factor for
  each metric; for a balanced factorial this is the Sobol first-order index)
  -> `analysis/`.

Usage: python scripts/analyze_program.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forest_acoustics.experiments.ablation import factorial_effects
from forest_acoustics.io import read_parquet
from forest_acoustics.visualization.phase_diagrams import plot_phase_diagram

ROOT = Path("results/program")
TIERS = ["t1_core", "t2_dynamics", "t3_capability", "t4_robustness",
         "t5_ugv_terrain", "t6_ugv_payload"]
# metric -> higher_is_better
METRICS = {
    "richness_recall": True,
    "occupancy_rmse": False,
    "occupancy_map_rmse": False,
    "rare_species_detection_probability": True,
    "localization_error_m": False,
    "vertical_guild_bias": False,
}


def _factor_cols(ag: pd.DataFrame) -> list[str]:
    return [c for c in ag.columns if c.startswith("factor_") and c != "factor_platform"]


def _best_platform_table(ag: pd.DataFrame, metric: str, higher: bool) -> pd.DataFrame:
    # `factor_platform` is the manifest platform identity (distinguishes e.g.
    # ugv vs ugv_array, which share the engine `platform` label).
    fac = _factor_cols(ag)
    col = f"{metric}_mean"
    rows = []
    for key, grp in ag.groupby(fac, dropna=False, sort=True):
        kt = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(fac, kt, strict=True))
        vals = grp[["factor_platform", col]].dropna(subset=[col]).sort_values("factor_platform")
        vals = vals[np.isfinite(vals[col])]
        if vals.empty:
            rec["best_platform"] = None
        else:
            idx = vals[col].idxmax() if higher else vals[col].idxmin()
            rec["best_platform"] = vals.loc[idx, "factor_platform"]
        rows.append(rec)
    return pd.DataFrame(rows)


def _first_order_indices(ag: pd.DataFrame, metric: str) -> pd.Series:
    """eta^2 (between-cell variance share) of each factor for a metric.

    Pooled across platforms on the aggregated per-cell means. For a balanced
    factorial this equals the Sobol first-order index."""
    col = f"{metric}_mean"
    df = ag[np.isfinite(ag[col])]
    if df.empty:
        return pd.Series(dtype=float)
    grand = df[col].mean()
    ss_total = float(((df[col] - grand) ** 2).sum())
    out = {}
    for f in [*_factor_cols(ag), "factor_platform"]:
        means = df.groupby(f)[col].transform("mean")
        ss_factor = float(((means - grand) ** 2).sum())
        out[f.replace("factor_", "")] = ss_factor / ss_total if ss_total > 0 else float("nan")
    return pd.Series(out).sort_values(ascending=False)


def _pair_axes(ag: pd.DataFrame) -> list[tuple[str, str]]:
    """Factor pairs (bare names) with >1 level each, most-varied first."""
    fac = [(c.replace("factor_", ""), ag[c].nunique()) for c in _factor_cols(ag)]
    multi = [name for name, n in sorted(fac, key=lambda t: -t[1]) if n > 1]
    return [(multi[i], multi[j]) for i in range(len(multi)) for j in range(i + 1, len(multi))]


def main() -> None:
    figures = ROOT / "figures"
    analysis = ROOT / "analysis"
    figures.mkdir(parents=True, exist_ok=True)
    analysis.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["# Platform-comparison program — results", ""]

    for tier in TIERS:
        agp = ROOT / tier / "aggregated_metrics.parquet"
        if not agp.exists():
            lines.append(f"## {tier}: (missing)\n")
            continue
        ag = read_parquet(agp)
        lines.append(f"## {tier}  ({ag['scenario_id'].nunique()} cells)")
        lines.append(f"factors: {', '.join(c.replace('factor_', '') for c in _factor_cols(ag))}\n")

        # phase diagrams: top 2 factor-pairs x available metrics
        pairs = _pair_axes(ag)[:2]
        for metric, higher in METRICS.items():
            if f"{metric}_mean" not in ag.columns:
                continue
            pc = _best_platform_table(ag, metric, higher)
            counts = pc["best_platform"].value_counts(dropna=False).to_dict()
            lines.append(f"- **{metric}** best-platform counts: {counts}")
            for fx, fy in pairs:
                plot_phase_diagram(
                    pc, fx, fy, out_path=figures / f"{tier}_{metric}_{fx}-x-{fy}.png",
                    title=f"{tier}: {metric} — best platform ({fx} x {fy})",
                )
        lines.append("")

        # first-order sensitivity indices (per metric)
        sens = {m: _first_order_indices(ag, m) for m in METRICS if f"{m}_mean" in ag.columns}
        sens_df = pd.DataFrame(sens).round(3)
        sens_df.to_parquet(analysis / f"{tier}_sensitivity_eta2.parquet")
        lines.append(f"first-order sensitivity (eta^2): analysis/{tier}_sensitivity_eta2.parquet")
        top = {m: s.head(3).to_dict() for m, s in sens.items() if not s.empty}
        lines.append(f"  top drivers: {top}\n")

    # causal-ablation tables (2-level factorial main effects + interactions).
    for tier in ("t1_core", "t6_ugv_payload"):
        tp = ROOT / tier / "aggregated_metrics.parquet"
        if not tp.exists():
            continue
        ag = read_parquet(tp)
        two_level = [c.replace("factor_", "") for c in _factor_cols(ag) if ag[c].nunique() == 2]
        lines.append(f"## Causal-ablation ({tier}, 2-level factors {two_level})\n")
        for metric in ("occupancy_rmse", "richness_recall", "rare_species_detection_probability",
                       "localization_error_m"):
            col = f"{metric}_mean"
            if col not in ag.columns or len(two_level) < 2:
                continue
            try:
                eff = factorial_effects(ag, two_level, col, group_cols=["factor_platform"])
                eff = eff.loc[:, ~eff.columns.duplicated()]  # dedupe grouping col
                eff.to_parquet(analysis / f"ablation_{tier}_{metric}.parquet")
                lines.append(f"- ablation_{tier}_{metric}.parquet written ({len(eff)} rows)")
            except Exception as e:  # noqa: BLE001
                lines.append(f"- {tier}/{metric}: factorial_effects failed ({e})")
        lines.append("")

    (ROOT / "README.md").write_text("\n".join(lines))
    n_png = len(list(figures.glob("*.png")))
    print(f"wrote {ROOT/'README.md'}, {n_png} figures, tables under {analysis}")


if __name__ == "__main__":
    main()

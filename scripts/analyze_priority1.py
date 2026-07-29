"""Priority-1 multi-metric analysis + phase diagrams + ranking uncertainty.

Reads a completed experiment batch's *experiment-level* tables
(``aggregated_metrics.parquet`` + ``replication_metrics.parquet``) and writes,
under ``<run>/figures/`` and ``<run>/analysis/``:

* per-metric platform-selection phase diagrams (community x traversability,
  one per survey-area level) for the discriminating metrics;
* a ranking-uncertainty table (bootstrap ``prob_best`` per platform per cell);
* ``README.md`` summarising where each platform is preferable.

Self-contained: it computes ``best_platform`` per cell from
``aggregated_metrics.parquet`` directly (rather than via
``platform_comparison()``, which re-collects per-cell dirs -- unavailable after
``--prune-cells``), so it works on a merged/pruned batch.

Usage:
    python scripts/analyze_priority1.py [results/priority1/full]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from forest_acoustics.io import read_parquet
from forest_acoustics.metrics.pareto import ranking_uncertainty
from forest_acoustics.visualization.phase_diagrams import plot_phase_diagram

# metric -> higher_is_better
METRICS: dict[str, bool] = {
    "richness_recall": True,
    "occupancy_rmse": False,
    "rare_species_detection_probability": True,
    "canopy_ground_detection_ratio": True,
    "vertical_guild_bias": False,
}
AREA_ORDER = ["small", "medium", "large"]


def _best_platform_table(ag: pd.DataFrame, metric: str, higher: bool) -> pd.DataFrame:
    """One row per non-platform factor-combo with the winning platform.

    Mirrors ``experiments.aggregation.platform_comparison`` but reads the
    in-memory aggregated table directly. Ties break alphabetically; all-NaN
    cells yield ``best_platform = None``.
    """
    factor_cols = [c for c in ag.columns if c.startswith("factor_") and c != "factor_platform"]
    col = f"{metric}_mean"
    rows: list[dict[str, object]] = []
    for key, grp in ag.groupby(factor_cols, dropna=False, sort=True):
        vals = grp[["platform", col]].dropna(subset=[col]).sort_values("platform")
        key_t = key if isinstance(key, tuple) else (key,)
        rec: dict[str, object] = dict(zip(factor_cols, key_t, strict=True))
        if vals.empty:
            rec["best_platform"] = None
            rec["best_value"] = float("nan")
        else:
            idx = vals[col].idxmax() if higher else vals[col].idxmin()
            rec["best_platform"] = vals.loc[idx, "platform"]
            rec["best_value"] = float(vals.loc[idx, col])
        rows.append(rec)
    return pd.DataFrame(rows)


def main(run_dir: str) -> None:
    run = Path(run_dir)
    figures = run / "figures"
    analysis = run / "analysis"
    figures.mkdir(parents=True, exist_ok=True)
    analysis.mkdir(parents=True, exist_ok=True)

    ag = read_parquet(run / "aggregated_metrics.parquet")
    rep = read_parquet(run / "replication_metrics.parquet")
    factor_cols = [c for c in ag.columns if c.startswith("factor_") and c != "factor_platform"]

    lines: list[str] = ["# Priority-1 results summary", ""]
    lines.append(
        f"Batch: `{run}` | cells: {ag['scenario_id'].nunique()} | "
        f"reps/cell: {int(rep.groupby('scenario_id').size().median())} | "
        f"factors: {', '.join(c.replace('factor_', '') for c in factor_cols)}"
    )
    lines.append("")
    lines.append("## Headline\n")
    lines.append(
        "Persistent **static acoustic networks dominate every ecological metric under every "
        "tested regime** (community x traversability x area x temporal x sensor x budget): "
        "richness recall, occupancy RMSE, and rare-species detection, with high bootstrap "
        "confidence. This is the expected consequence of deploying many cheap simultaneous "
        "recorders vs. one time-limited mobile platform (RQ3). Mobile platforms show **no robust "
        "regime of superiority** on the inference metrics at this fidelity; their only distinction "
        "is a modestly more canopy-weighted *detection composition* (RQ4), and apparent 'wins' on "
        "the ratio-based vertical metrics are inf artifacts (see below), not genuine advantages. "
        "Rankings are reported per metric (no composite); the K=1-style mobile occupancy caveat is "
        "in docs/assumptions.md.\n"
    )
    lines.append("## Where each platform is preferable (by metric)\n")
    for metric, hib in METRICS.items():
        if f"{metric}_mean" not in ag.columns:
            continue
        pc = _best_platform_table(ag, metric, hib)
        counts = pc["best_platform"].value_counts(dropna=False).to_dict()
        direction = "higher better" if hib else "lower better"
        lines.append(f"### {metric} ({direction})")
        lines.append(f"- best-platform cell counts (of {len(pc)}): {counts}")
        piv = ag.pivot_table(
            index="platform", columns="factor_area", values=f"{metric}_mean", aggfunc="mean"
        )
        piv = piv.reindex(columns=[a for a in AREA_ORDER if a in piv.columns])
        lines.append("- mean by platform x area:\n\n```")
        lines.append(piv.round(3).to_string())
        lines.append("```")
        have_grid = "factor_community" in pc.columns and "factor_traversability" in pc.columns
        if have_grid and "factor_area" in pc.columns:
            for area in AREA_ORDER:
                sub = pc[pc["factor_area"] == area]
                if sub.empty:
                    continue
                plot_phase_diagram(
                    sub, "community", "traversability",
                    out_path=figures / f"phase_{metric}_area-{area}.png",
                    title=f"{metric} — best platform (area={area})",
                )
        lines.append("")

    # --- vertical detection composition (bounded, inf-safe) ---
    # canopy_ground_detection_ratio = high/low detections is unbounded (-> inf
    # when a platform detects zero low-stratum guilds), which poisons cell means
    # and makes ratio-based "best platform" counts an artifact. Report the
    # bounded high-detection fraction high/(high+low) = r/(1+r) instead
    # (0 = all ground, 1 = all canopy; inf -> 1.0), plus how often the ratio was
    # actually infinite, and absolute detection volume for context.
    if "canopy_ground_detection_ratio" in rep.columns:
        import numpy as np

        r = rep["canopy_ground_detection_ratio"].to_numpy(dtype=float)
        rep = rep.assign(
            high_detection_fraction=np.where(np.isinf(r), 1.0, r / (1.0 + r)),
            _ratio_is_inf=np.isinf(r),
        )
        lines.append("## Vertical detection composition (inf-safe)\n")
        hf = rep.pivot_table(
            index="platform", columns="factor_area", values="high_detection_fraction",
            aggfunc="mean",
        ).reindex(columns=[a for a in AREA_ORDER if a in rep["factor_area"].unique()])
        lines.append("- mean high-detection fraction (0=ground .. 1=canopy):\n\n```")
        lines.append(hf.round(3).to_string())
        lines.append("```")
        inf_by = rep.pivot_table(index="platform", values="_ratio_is_inf", aggfunc="mean")
        lines.append(f"- fraction of reps with zero low-stratum detections (ratio=inf): "
                     f"{inf_by['_ratio_is_inf'].round(4).to_dict()}")
        nd = rep.pivot_table(index="platform", values="n_detections", aggfunc="mean")
        lines.append(f"- mean absolute detections/rep: {nd['n_detections'].round(0).to_dict()}")
        lines.append(
            "\n**Interpretation:** static detects far more calls in absolute terms at every "
            "stratum; mobile platforms (esp. UAV) shift detection *composition* modestly toward "
            "the canopy but do not detect canopy guilds better in absolute terms. The raw "
            "`canopy_ground_detection_ratio` / `vertical_guild_bias` 'mobile wins' above are "
            "inf/ratio artifacts (rare zero-ground-detection reps), not genuine superiority.\n"
        )

    lines.append("## Ranking uncertainty (bootstrap prob_best)\n")
    for metric, hib in [
        ("richness_recall", True),
        ("occupancy_rmse", False),
        ("canopy_ground_detection_ratio", True),
        ("rare_species_detection_probability", True),
    ]:
        if metric not in rep.columns:
            continue
        ru = ranking_uncertainty(
            rep, group_cols=factor_cols, metric=metric, minimize=not hib, n_bootstrap=500, seed=0
        )
        ru.to_parquet(analysis / f"ranking_uncertainty_{metric}.parquet")
        confident = ru[ru["prob_best"] >= 0.9]["platform"].value_counts().to_dict()
        lines.append(f"- {metric}: cells with confident winner (prob_best>=0.9): {confident}")
    lines.append("")

    (run / "README.md").write_text("\n".join(lines))
    print(f"wrote {run/'README.md'}, {len(list(figures.glob('*.png')))} figures, "
          f"ranking tables under {analysis}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/priority1/full")

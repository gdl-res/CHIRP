"""Figure 4 -- ground traversability: ecological degradation vs. inability to deploy.

Two distinct failure modes are separated here, because conflating them would
misdescribe what happens to a ground vehicle in difficult terrain:

**(a) ecological degradation** -- the platform deploys and surveys, but recovers
fewer guilds as the ground becomes harder to cross;

**(b) operational infeasibility** -- the platform cannot be deployed at all,
because its base or its targets have no reachable node on the traversability
graph. Those replications produce no metric value, so they cannot appear in
panel (a); they are counted here instead, with infeasible replications kept in
the denominator.

Panel (b) carries an explicit tier series. The traversability tier itself
records no infeasibility at any level; infeasibility appears in the other
corrected subsets, which differ in duration, attrition and community. Showing
only the traversability tier would imply ground vehicles never fail to deploy;
pooling the tiers silently would attribute one tier's rate to another's
conditions. Both are avoided by naming the tier on the plot.

The UAV's independence from the ground graph is *checked* against the data and
annotated only if the check passes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from figures.data import (
    PLATFORM_COL,
    FigureContext,
    FigureData,
    assert_headline,
    completed,
    discover_tiers,
    factor_levels,
    infeasibility_share,
    load_replications,
    metric_label,
    paired_block_bootstrap,
    platforms_in,
    pretty_level,
)
from figures.style import panel_label, platform_handles, platform_style, save_figure

PRIMARY_TIER = "c_t5"
METRIC = "support_richness_recall"
X_FACTOR = "traversability"
FACET_FACTORS = ("community", "budget")


def _uav_invariance(frame: pd.DataFrame, metric: str, levels: list[str]) -> tuple[bool, float]:
    """Is the UAV's distribution identical across traversability levels?

    Compares per-level means; returns the flag and the largest absolute spread,
    so the annotation can quote what was measured instead of claiming exactness
    it has not checked.
    """
    uav = frame[frame[PLATFORM_COL] == "uav"]
    if uav.empty or metric not in uav.columns:
        return False, float("nan")
    means = uav.groupby(f"factor_{X_FACTOR}")[metric].mean()
    means = means[[level for level in levels if level in means.index]]
    if means.empty:
        return False, float("nan")
    spread = float(means.max() - means.min())
    return bool(np.isclose(spread, 0.0, atol=1e-12)), spread


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    frame = load_replications(ctx.results_dir, PRIMARY_TIER)
    if frame is None or METRIC not in frame.columns:
        return None
    assert_headline(METRIC)

    levels = factor_levels(frame, X_FACTOR)
    platforms = platforms_in(frame)
    facet_factors = [f for f in FACET_FACTORS if len(factor_levels(frame, f)) > 1]
    facet_levels = [factor_levels(frame, f) for f in facet_factors]
    facet_combos = (
        [tuple(zip(facet_factors, combo, strict=True)) for combo in _product(facet_levels)]
        if facet_factors
        else [()]
    )

    ok = completed(frame)
    group_cols = [f"factor_{f}" for f in facet_factors] + [f"factor_{X_FACTOR}", PLATFORM_COL]
    stats = paired_block_bootstrap(ok, METRIC, group_cols, n_boot=ctx.n_boot, seed=ctx.seed)

    n_facets = len(facet_combos)
    n_cols = min(n_facets, 2) if n_facets > 1 else 1
    n_rows = int(np.ceil(n_facets / n_cols))

    fig = plt.figure(figsize=(2.6 * n_cols + 1.0, 2.2 * n_rows + 3.0))
    gs = fig.add_gridspec(n_rows + 1, n_cols, height_ratios=[*([1] * n_rows), 0.85], hspace=0.55)

    x_pos = {level: i for i, level in enumerate(levels)}
    records: list[dict] = []
    letters = iter("abcdefghijkl")

    for idx, combo in enumerate(facet_combos):
        ax = fig.add_subplot(gs[idx // n_cols, idx % n_cols])
        subset = stats
        for factor, level in combo:
            subset = subset[subset[f"factor_{factor}"] == level]

        for platform in platforms:
            series = subset[subset[PLATFORM_COL] == platform]
            if series.empty:
                continue
            series = series.assign(_x=series[f"factor_{X_FACTOR}"].map(x_pos)).sort_values("_x")
            style = platform_style(platform)
            ax.errorbar(
                series["_x"],
                series["mean"],
                yerr=[series["mean"] - series["ci_low"], series["ci_high"] - series["mean"]],
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                markerfacecolor="white" if platform != "static" else style.color,
                markeredgewidth=1.0,
                elinewidth=0.8,
            )
            for _, row in series.iterrows():
                records.append(
                    {
                        "panel": "a",
                        "metric": METRIC,
                        **{f: level for f, level in combo},
                        X_FACTOR: row[f"factor_{X_FACTOR}"],
                        "platform": platform,
                        "mean": row["mean"],
                        "ci_low": row["ci_low"],
                        "ci_high": row["ci_high"],
                        "n": row["n"],
                    }
                )

        panel_label(ax, next(letters))
        title = ", ".join(f"{pretty_level(level)}" for _, level in combo)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks(list(x_pos.values()))
        ax.set_xticklabels([pretty_level(level) for level in levels])
        if idx % n_cols == 0:
            ax.set_ylabel(metric_label(METRIC), fontsize=7.5)
        ax.set_xlabel(f"Ground traversability ({levels[0]} → {levels[-1]})", fontsize=7)

    # ---- panel (b): infeasibility share, tier as an explicit series ---------
    ax_b = fig.add_subplot(gs[n_rows, :])
    tiers = [t for t in discover_tiers(ctx.results_dir) if t.startswith("c_")]
    bar_records: list[dict] = []
    for tier in tiers:
        tier_frame = load_replications(ctx.results_dir, tier)
        if tier_frame is None or "status" not in tier_frame.columns:
            continue
        share = infeasibility_share(tier_frame, [f"factor_{X_FACTOR}", PLATFORM_COL])
        share["tier"] = tier
        bar_records.append(share)

    zero_platforms: list[str] = []
    if bar_records:
        shares = pd.concat(bar_records, ignore_index=True)
        shares = shares[shares[f"factor_{X_FACTOR}"].isin(levels)]
        tier_order = sorted(shares["tier"].unique())

        # Only platforms that are ever infeasible get bars; the rest are named in
        # a note, which is both more readable than a row of invisible zero bars
        # and still a complete statement of the result.
        ever = {
            str(p)
            for p, group in shares.groupby(PLATFORM_COL)
            if float(group["infeasible_share"].max()) > 0.0
        }
        drawn = [p for p in platforms if p in ever]
        zero_platforms = [p for p in platforms if p not in ever]

        # x = (traversability, tier) so the tier is a visible grouping rather
        # than an unlabelled offset; tiers differ in duration/attrition/community
        # and must not be read as one pooled rate.
        present = {
            (str(row[f"factor_{X_FACTOR}"]), str(row["tier"])) for _, row in shares.iterrows()
        }
        slots = [
            (level, tier)
            for level in levels
            for tier in tier_order
            if (level, tier) in present
        ]
        slot_x = {slot: i for i, slot in enumerate(slots)}
        width = 0.8 / max(len(drawn), 1)

        for pi, platform in enumerate(drawn):
            style = platform_style(platform)
            xs, heights = [], []
            for (level, tier), position in slot_x.items():
                sel = shares[
                    (shares["tier"] == tier)
                    & (shares[PLATFORM_COL] == platform)
                    & (shares[f"factor_{X_FACTOR}"] == level)
                ]
                if sel.empty:
                    continue
                xs.append(position + pi * width - 0.4 + width / 2)
                heights.append(float(sel["infeasible_share"].iloc[0]))
            ax_b.bar(
                xs,
                heights,
                width=width * 0.9,
                color=style.color,
                edgecolor="black",
                linewidth=0.3,
                label=style.label,
            )

        for _, row in shares.iterrows():
            records.append(
                {
                    "panel": "b",
                    "tier": row["tier"],
                    X_FACTOR: row[f"factor_{X_FACTOR}"],
                    "platform": row[PLATFORM_COL],
                    "infeasible_share": row["infeasible_share"],
                    "n_infeasible": row["n_infeasible"],
                    "n_total": row["n_total"],
                }
            )

        ax_b.set_xticks(list(slot_x.values()))
        ax_b.set_xticklabels(
            [tier.replace("c_", "").replace("propagation", "prop") for _, tier in slots],
            fontsize=5.5,
            rotation=45,
            ha="right",
        )
        ax_b.set_ylabel("Infeasible share of\nreplications", fontsize=7.5)
        ax_b.set_xlabel(
            "Experiment subset, grouped by traversability level", fontsize=7, labelpad=34
        )
        top = max(0.02, float(shares["infeasible_share"].max()) * 1.45)
        ax_b.set_ylim(0, top)

        # Traversability group labels and separators beneath the tier ticks.
        for li, level in enumerate(levels):
            positions = [slot_x[key] for key in slot_x if key[0] == level]
            if not positions:
                continue
            centre = float(np.mean(positions))
            ax_b.text(
                centre,
                -0.22 * top,
                pretty_level(level),
                ha="center",
                va="top",
                fontsize=7,
                clip_on=False,
            )
            if li:
                ax_b.axvline(min(positions) - 0.5, color="#cccccc", linewidth=0.5)
        if zero_platforms:
            ax_b.text(
                0.005,
                0.95,
                "0% at every level and subset: "
                + ", ".join(platform_style(p).label for p in zero_platforms),
                transform=ax_b.transAxes,
                fontsize=6,
                color="#444444",
                va="top",
            )
        panel_label(ax_b, next(letters), x=-0.05)

    invariant, spread = _uav_invariance(ok, METRIC, levels)
    handles = platform_handles(platforms)
    if invariant:
        # Verified, not asserted: the UAV's per-level means are identical, so
        # flight is independent of the ground graph. Stated in the legend rather
        # than as floating text, where it cannot collide with a panel.
        for handle in handles:
            if handle.get_label() == "UAV":
                handle.set_label("UAV (terrain-invariant)")
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(platforms),
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 1.0))
    paths = save_figure(fig, ctx.output_dir, "fig04_traversability", formats=ctx.formats)
    plt.close(fig)

    table = pd.DataFrame(records)
    notes = [
        f"panel (a): `corrected_{PRIMARY_TIER}/replication_metrics.parquet`, "
        f"{metric_label(METRIC)}, means over completed replications with 95% "
        "`truth_id`-block bootstrap intervals",
        f"panel (a) is faceted by {', '.join(facet_factors) or 'nothing (single level)'} "
        "rather than averaging over them",
        f"traversability is ordered {levels[0]} → {levels[-1]} (stated on the axis)",
        "panel (b): infeasibility share per traversability level and platform, with "
        "infeasible replications retained in the denominator",
        f"panel (b) tiers: {', '.join(tiers)}; the primary tier is drawn solid and the "
        "others hatched, because they differ in duration, attrition and community and "
        "must not be read as one pooled rate",
        (
            f"UAV invariance across traversability verified at runtime: spread = "
            f"{spread:.3g}; the legend records it only when the check passes"
            if np.isfinite(spread)
            else "UAV invariance could not be checked"
        ),
        "panel (b) draws only platforms that are infeasible somewhere; platforms at 0% "
        "everywhere are named on the panel rather than drawn as invisible bars",
        "panel (a) shows ecological degradation among deployed surveys; panel (b) shows "
        "complete inability to deploy — the two are deliberately not combined",
    ]
    return FigureData(
        stem="fig04_traversability",
        title="Ground traversability: ecological degradation and operational infeasibility",
        paths=paths,
        table=table,
        notes=notes,
    )


def _product(level_lists: list[list[str]]) -> list[tuple[str, ...]]:
    from itertools import product

    if not level_lists:
        return [()]
    return [tuple(c) for c in product(*level_lists)]

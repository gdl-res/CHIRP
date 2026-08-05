"""The synthesis figure: how far must each mechanism move to change the choice?

Every other figure in this programme shows one mechanism in detail. This one
answers the question a reader actually arrives with — *how much would have to be
different before I should buy something else* — by putting all the swept
mechanisms on one panel in units of "distance from the nominal setting".

Each mechanism contributes one row. The row shows, per scenario context, how far
along that mechanism's axis the preferred platform changes: a bar reaching the
end of the axis means the preference never changed anywhere in the tested range,
which is a stronger statement than any single crossover value.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts"))

from sensitivity import design  # noqa: E402

from figures.data import FigureContext, FigureData, assert_headline  # noqa: E402
from figures.sensitivity.common import (  # noqa: E402
    context_label,
    load_table,
    metric_label,
    panel_letter,
)
from figures.style import TIE_COLOR, panel_label, save_figure, shared_legend  # noqa: E402

PRIMARY_METRIC = "support_richness_recall"

#: One entry per swept mechanism: the table it lives in, the factor that carries
#: its axis, the numeric value of each level, and how to describe the axis.
MECHANISMS = [
    {
        "key": "uav_noise",
        "table": "sensitivity_uav_noise_dwell",
        "factor": "factor_uav_noise",
        "swept": "uav",
        "label": "UAV self-noise offset",
        "unit": "dB",
        "values": lambda: {
            design.level_name("noise", o): o for o in design.UAV_NOISE_OFFSETS_DB
        },
        "nominal": 0.0,
    },
    {
        "key": "uav_dwell",
        "table": "sensitivity_uav_noise_dwell",
        "factor": "factor_uav_dwell",
        "swept": "uav",
        "label": "UAV dwell",
        "unit": "x nominal",
        "values": lambda: {design.level_name("dwell", m): m for m in design.DWELL_MULTIPLIERS},
        "nominal": 1.0,
    },
    {
        "key": "ugv_dwell",
        "table": "sensitivity_ugv_dwell_payload",
        "factor": "factor_ugv_dwell",
        "swept": "ugv",
        "label": "UGV dwell",
        "unit": "x nominal",
        "values": lambda: {design.level_name("dwell", m): m for m in design.DWELL_MULTIPLIERS},
        "nominal": 1.0,
    },
    {
        "key": "ugv_payload",
        "table": "sensitivity_ugv_dwell_payload",
        "factor": "factor_ugv_payload",
        "swept": "ugv",
        "label": "UGV payload advantage",
        "unit": "interpolation weight",
        "values": lambda: {design.level_name("payload", w): w for w in design.PAYLOAD_WEIGHTS},
        "nominal": 1.0,
    },
    {
        "key": "static_effort",
        "table": "sensitivity_static_effort",
        "factor": "factor_static_effort",
        "swept": "static",
        "label": "Static station effort",
        "unit": "stations",
        "values": lambda: {
            design.level_name("effort", m): round(design.STATIC_NOMINAL_STATIONS * m)
            for m in design.STATIC_EFFORT_MULTIPLIERS
        },
        "nominal": float(design.STATIC_NOMINAL_STATIONS),
    },
]


def _boundary_rows(mechanism: dict, comparator: str) -> pd.DataFrame:
    """Where along one mechanism's axis the preference against `comparator` flips."""
    table = load_table(str(mechanism["table"]))
    if table is None:
        return pd.DataFrame()

    swept = str(mechanism["swept"])
    subset = table[
        (table["metric"] == PRIMARY_METRIC)
        & (
            ((table["platform_a"] == swept) & (table["platform_b"] == comparator))
            | ((table["platform_a"] == comparator) & (table["platform_b"] == swept))
        )
    ].copy()
    if subset.empty:
        return pd.DataFrame()

    flip = subset["platform_a"] == comparator
    subset["difference"] = subset["mean_difference"] * np.where(flip, -1.0, 1.0)
    values = mechanism["values"]()
    subset["axis_value"] = subset[str(mechanism["factor"])].map(values)

    rows = []
    for (context, attenuation), cell in subset.groupby(
        ["factor_context", "factor_attenuation"]
    ):
        # Average over the *other* swept factor of the same table, if any: the
        # question here is the marginal reach of this mechanism. The detailed,
        # unpooled view is the per-mechanism heatmap figure.
        marginal = cell.groupby("axis_value")["difference"].mean().sort_index()
        if marginal.empty:
            continue
        sign = np.sign(marginal.to_numpy())
        crossing = None
        for i in range(len(marginal) - 1):
            if sign[i] != 0 and sign[i + 1] != 0 and sign[i] != sign[i + 1]:
                crossing = (float(marginal.index[i]), float(marginal.index[i + 1]))
                break
        rows.append(
            {
                "mechanism": mechanism["key"],
                "mechanism_label": mechanism["label"],
                "unit": mechanism["unit"],
                "comparator": comparator,
                "factor_context": context,
                "factor_attenuation": attenuation,
                "axis_min": float(marginal.index.min()),
                "axis_max": float(marginal.index.max()),
                "nominal": float(mechanism["nominal"]),
                "crossing_low": crossing[0] if crossing else np.nan,
                "crossing_high": crossing[1] if crossing else np.nan,
                "preference_changes": crossing is not None,
                "difference_at_nominal": float(
                    marginal.get(float(mechanism["nominal"]), np.nan)
                ),
            }
        )
    return pd.DataFrame(rows)


def build(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    assert_headline(PRIMARY_METRIC)

    frames = [
        _boundary_rows(mechanism, "static")
        for mechanism in MECHANISMS
        if mechanism["swept"] != "static"
    ]
    frames += [_boundary_rows(MECHANISMS[-1], comparator) for comparator in ("uav", "ugv")]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return None
    boundaries = pd.concat(frames, ignore_index=True)

    keys = boundaries[["mechanism", "mechanism_label", "unit", "comparator"]].drop_duplicates()
    contexts = [c for c in design.CTX_A9 if c in set(boundaries["factor_context"])]
    attenuations = sorted(boundaries["factor_attenuation"].unique())

    fig, axes = plt.subplots(
        len(keys), len(attenuations),
        figsize=(3.1 * len(attenuations) + 1.4, 1.05 * len(keys) + 1.9),
        squeeze=False, sharex="row",
    )

    for r, (_, key) in enumerate(keys.iterrows()):
        for c, attenuation in enumerate(attenuations):
            ax = axes[r][c]
            cell = boundaries[
                (boundaries["mechanism"] == key["mechanism"])
                & (boundaries["comparator"] == key["comparator"])
                & (boundaries["factor_attenuation"] == attenuation)
            ]
            for y, context in enumerate(contexts):
                match = cell[cell["factor_context"] == context]
                if match.empty:
                    continue
                row = match.iloc[0]
                ax.plot(
                    [row["axis_min"], row["axis_max"]], [y, y],
                    color="#d0d0d0", linewidth=4, solid_capstyle="butt", zorder=1,
                )
                if bool(row["preference_changes"]):
                    ax.plot(
                        [row["crossing_low"], row["crossing_high"]], [y, y],
                        color="#1a1a1a", linewidth=4, solid_capstyle="butt", zorder=3,
                    )
                ax.plot(
                    [row["nominal"]], [y], marker="|", markersize=9,
                    color="#c0392b", markeredgewidth=1.6, zorder=4,
                )
            ax.set_yticks(range(len(contexts)))
            ax.set_yticklabels(
                [context_label(x).replace("\n", ", ") for x in contexts] if c == 0 else [],
                fontsize=5,
            )
            ax.set_ylim(-0.6, len(contexts) - 0.4)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(f"attenuation: {attenuation}", fontsize=6)
            if c == len(attenuations) - 1:
                ax.text(
                    1.02, 0.5,
                    f"{key['mechanism_label']}\nvs {key['comparator']}",
                    transform=ax.transAxes, fontsize=5.5, va="center", linespacing=1.3,
                )
            ax.set_xlabel(f"{key['mechanism_label']} ({key['unit']})", fontsize=5.5)
            panel_label(ax, panel_letter(r * len(attenuations) + c), x=-0.02, y=1.1)

    from matplotlib.lines import Line2D

    shared_legend(
        fig,
        [
            Line2D([0], [0], color="#d0d0d0", linewidth=4, label="Tested range"),
            Line2D([0], [0], color="#1a1a1a", linewidth=4,
                   label="Interval containing the preference change"),
            Line2D([0], [0], color="#c0392b", marker="|", markersize=9, linestyle="none",
                   markeredgewidth=1.6, label="Nominal setting"),
            Line2D([0], [0], color=TIE_COLOR, linewidth=4,
                   label="No change anywhere in range (bar stays grey)"),
        ],
        ncol=2,
    )
    fig.suptitle(
        "How far each mechanism must move before the preferred platform changes",
        fontsize=8, y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.12, 0.88, 0.94))
    paths = save_figure(
        fig, ctx.output_dir, "fig_decision_boundaries_summary", formats=ctx.formats
    )
    plt.close(fig)

    return FigureData(
        stem="fig_decision_boundaries_summary",
        title="How far each mechanism must move before the preferred platform changes",
        paths=paths,
        table=boundaries,
        notes=[
            "Sources: the three Analysis-1 sensitivity CSVs.",
            "A grey bar with no black segment means the preferred platform did "
            "not change anywhere in the tested range — a stronger statement "
            "than any single crossover value.",
            "Within a mechanism's own table the *other* swept factor is averaged "
            "over, because this figure reports each mechanism's marginal reach; "
            "the unpooled joint view is the per-mechanism heatmap figure.",
            "Contexts and attenuation levels are never pooled.",
            f"Metric: {metric_label(PRIMARY_METRIC)}.",
        ],
    )

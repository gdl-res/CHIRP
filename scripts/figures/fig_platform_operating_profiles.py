"""Qualitative operating profiles of the three PAM survey architectures.

Three radar panels -- Static, UAV, UGV -- on identical axes and an identical
radial scale, so the panels are read against each other rather than each
against itself.

This figure is a **qualitative synthesis**, not a plot of simulation output.
Nothing here is a normalized empirical score: the tiers summarize architectural
properties (some of which, marked by the dagger, were never exercised by the
experiments) rather than measured performance. It is therefore deliberately
*not* registered in ``scripts/make_paper_v2_figures.py``, whose builders are all
validated against the analysis tables before they are allowed to draw. Keeping
it out of that programme keeps the invariant "every paper_v2 figure reproduces a
number in the tables" true.

The single source of truth for what is drawn is ``PLATFORM_TIERS``: the polygon
radii are derived from it at draw time through ``TIER_VALUES``, and a set of
assertions checks the mapping before any drawing happens. There is no
second, hand-maintained list of radii to fall out of step with it.

Colours, typography and export settings come from ``scripts/figures/style.py``,
so a platform is the same grey / blue / orange here as in every other figure of
the manuscript.

    python scripts/figures/fig_platform_operating_profiles.py

writes ``figures/fig_platform_operating_profiles.{pdf,svg,png}``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.patheffects import withStroke

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from figures.style import apply_style, platform_style, save_figure  # noqa: E402

__all__ = ["PLATFORM_TIERS", "TIER_VALUES", "build_figure", "build_ring", "main"]

STEM = "fig_platform_operating_profiles"

#: Ordinal tier scale. Five levels, low to high.
TIER_VALUES = {
    "D": 1,
    "C": 2,
    "B": 3,
    "A": 4,
    "S": 5,
}

#: Words the tier letters stand for, in ascending order -- used for the shared
#: legend strip so the letters are never left unexplained.
TIER_WORDS = (
    ("D", "Limited"),
    ("C", "Low"),
    ("B", "Moderate"),
    ("A", "Strong"),
    ("S", "Excellent"),
)

#: Axis order, clockwise from the top of every panel. This tuple fixes the
#: order for all three panels; the per-platform dictionaries below are read
#: through it, never in their own insertion order.
KPIS = (
    "Acoustic quietness",
    "Temporal persistence",
    "Multimodal monitoring†",
    "Relocation flexibility",
    "Ground-obstacle independence",
    "Sensor payload",
)

#: Two-line forms of the axis labels, so a long label does not reach into the
#: neighbouring panel. Keyed by the KPI itself, so a renamed axis fails loudly.
KPI_WRAPPED = {
    "Acoustic quietness": "Acoustic\nquietness",
    "Temporal persistence": "Temporal\npersistence",
    "Multimodal monitoring†": "Multimodal\nmonitoring†",
    "Relocation flexibility": "Relocation\nflexibility",
    "Ground-obstacle independence": "Ground-obstacle\nindependence",
    "Sensor payload": "Sensor\npayload",
}

PLATFORM_TIERS = {
    "Static": {
        "Acoustic quietness": "S",
        "Temporal persistence": "S",
        "Multimodal monitoring†": "B",
        "Relocation flexibility": "D",
        "Ground-obstacle independence": "B",
        "Sensor payload": "A",
    },
    "UAV": {
        "Acoustic quietness": "D",
        "Temporal persistence": "C",
        "Multimodal monitoring†": "A",
        "Relocation flexibility": "S",
        "Ground-obstacle independence": "S",
        "Sensor payload": "C",
    },
    "UGV": {
        "Acoustic quietness": "A",
        "Temporal persistence": "A",
        "Multimodal monitoring†": "S",
        "Relocation flexibility": "A",
        "Ground-obstacle independence": "C",
        "Sensor payload": "S",
    },
}

#: Panel order, left to right, and the key each panel takes from
#: ``figures.style.PLATFORM_STYLE`` so the colours match the rest of the paper.
PANELS = (
    ("Static", "static"),
    ("UAV", "uav"),
    ("UGV", "ugv"),
)

SUPTITLE = "Qualitative operating profiles of PAM survey architectures"

SCENARIO_RULES = (
    "Static — short, persistent surveys",
    "UAV — ground-inaccessible sites",
    "UGV — long traversable missions and high-payload multisensing",
)

FOOTNOTE = (
    "† Multimodal monitoring and landed/perched UAV mitigation are "
    "prospective and were not evaluated in the simulation experiments."
)

QUALIFICATION = (
    "Qualitative synthesis, not normalized empirical scores. Preferred "
    "architecture depends on survey duration, terrain and mission feasibility."
)

#: Radial extent of the *data*: tier 1 (D) to tier 5 (S).
R_MIN, R_MAX = 1.0, 5.0

#: The axes are drawn from slightly inside the D ring so that ring is a visible
#: circle rather than a degenerate point at the origin. The plotted range is
#: unchanged -- a D vertex still sits exactly on the innermost ring, in every
#: panel -- this only stops three polygons collapsing onto the centre.
R_FLOOR = 0.45

#: Radius, in tier units, at which the axis labels sit outside the outer ring.
R_LABEL = 5.45

#: Page geometry, in inches. The layout is placed explicitly rather than
#: through ``subplots``: three radar panels whose labels reach well outside
#: their axes cannot be spaced reliably by a solver that only knows about the
#: axes boxes, and the failure mode is one panel's label sitting on top of the
#: next panel's.
FIG_W, FIG_H = 7.09, 4.25  # 7.09 in = 180 mm, the reduced width to survive
PANEL_DIAMETER = 1.10

#: Canvas for one panel on its own. Sized as the slot that panel occupies in
#: the composite (one third of 180 mm), so a panel placed at ~0.32\textwidth
#: reproduces the type sizes the composite was checked at, and so the three
#: files crop to *identical* bounding boxes -- the axis labels are the same six
#: strings at the same six positions in every panel, and nothing else in the
#: figure reaches further out. Identical crops are what lets the three sit side
#: by side at one scale without any per-file fiddling.
PANEL_FIG_W, PANEL_FIG_H = 2.36, 1.62
PANEL_CENTER_Y = 2.62
PANEL_CENTERS_X = (1.182, 3.545, 5.908)

#: Baselines for the supporting text, in inches from the bottom of the figure.
Y_SUPTITLE = 4.08
Y_PANEL_TITLE = 3.62
Y_TIER_LEGEND = 1.56
Y_RULES = (1.30, 1.10, 0.90)
Y_FOOTNOTE = 0.62
Y_QUALIFICATION = 0.40

GRID_COLOR = "0.72"
TEXT_COLOR = "0.25"


def _validate() -> None:
    """Check the tier table before anything is drawn.

    Every failure here would otherwise surface as a quietly wrong polygon,
    which is the one failure mode a figure like this cannot be trusted to
    reveal on inspection.
    """
    assert set(TIER_VALUES) == {"D", "C", "B", "A", "S"}, "unexpected tier letters"
    assert sorted(TIER_VALUES.values()) == [1, 2, 3, 4, 5], "tier values must be 1..5"
    assert len(KPIS) == 6, f"expected six axes, got {len(KPIS)}"
    assert len(set(KPIS)) == 6, "axis names must be unique"
    assert set(KPI_WRAPPED) == set(KPIS), "wrapped labels do not cover the axes"

    for platform, tiers in PLATFORM_TIERS.items():
        assert set(tiers) == set(KPIS), (
            f"{platform} does not carry exactly the six shared axes: "
            f"missing {sorted(set(KPIS) - set(tiers))}, extra {sorted(set(tiers) - set(KPIS))}"
        )
        assert len(tiers) == len(KPIS), f"{platform} has a duplicate axis key"
        for kpi, tier in tiers.items():
            assert tier in TIER_VALUES, f"{platform}/{kpi}: {tier!r} is not one of D, C, B, A, S"

    names = [name for name, _ in PANELS]
    assert names == list(PLATFORM_TIERS), "panel order must match the tier table"


def tier_radii(platform: str) -> list[float]:
    """The six radii for ``platform``, in ``KPIS`` order, from the tier table."""
    tiers = PLATFORM_TIERS[platform]
    values = [float(TIER_VALUES[tiers[kpi]]) for kpi in KPIS]
    assert len(values) == len(KPIS), "radii and axis labels are out of step"
    return values


def _closed(angles: np.ndarray, values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Close the polygon by repeating the *first computed* vertex."""
    closed_angles = np.concatenate([angles, angles[:1]])
    closed_values = np.asarray(values + values[:1], dtype=float)
    assert closed_values[-1] == closed_values[0], "polygon does not close on its first value"
    assert closed_values.size == len(KPIS) + 1, "closed polygon has the wrong vertex count"
    return closed_angles, closed_values


def _draw_panel(ax: Any, platform: str, color: str, angles: np.ndarray) -> None:
    values = tier_radii(platform)
    theta, radius = _closed(angles, values)

    # Clockwise from the top, so the axis order reads the way it is listed.
    ax.set_theta_offset(np.pi / 2.0)
    ax.set_theta_direction(-1)

    ax.set_ylim(R_FLOOR, R_MAX)
    ax.set_yticks([float(v) for v in sorted(TIER_VALUES.values())])
    ax.set_yticklabels([letter for letter, _ in TIER_WORDS], fontsize=6.0, color=TEXT_COLOR)
    ax.set_rlabel_position(30.0)
    for label in ax.get_yticklabels():
        # The ring letters have to stay readable where a polygon edge passes
        # through them, and no single label angle is clear in all three panels.
        # A thin white halo keeps them legible without punching an opaque hole
        # in the fill the way a background box does.
        label.set_path_effects([withStroke(linewidth=1.8, foreground="white")])
        label.set_zorder(6)
    ax.yaxis.set_zorder(6)

    ax.set_xticks(angles)
    ax.set_xticklabels([])
    ax.grid(True, color=GRID_COLOR, linewidth=0.5)
    ax.spines["polar"].set_linewidth(0.6)
    ax.spines["polar"].set_color(GRID_COLOR)
    ax.tick_params(axis="y", pad=0.0)

    ax.fill(theta, radius, color=color, alpha=0.18, linewidth=0.0, zorder=2)
    # An S vertex sits exactly on the outer boundary, where the axes patch
    # would otherwise slice the stroke and the marker in half. Drawing the
    # outline and the vertices unclipped keeps a top-tier dot a whole circle
    # and a top-tier edge its full width, without inflating the radial range
    # past 5 and pulling the S ring in off the rim.
    ax.plot(
        theta,
        radius,
        color=color,
        linewidth=2.0,
        solid_joinstyle="round",
        zorder=3,
        clip_on=False,
    )
    ax.plot(
        theta[:-1],
        radius[:-1],
        linestyle="none",
        marker="o",
        markersize=4.0,
        color=color,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=4,
        clip_on=False,
    )

    for angle, kpi in zip(angles, KPIS, strict=True):
        ax.text(
            angle,
            R_LABEL,
            KPI_WRAPPED[kpi],
            ha=_horizontal_alignment(angle),
            va=_vertical_alignment(angle),
            fontsize=6.0,
            color=TEXT_COLOR,
            linespacing=1.2,
            clip_on=False,
        )


def _horizontal_alignment(angle: float) -> str:
    """Anchor a label on the side of the ring it sits on, so text points out."""
    x = np.sin(angle)  # clockwise from the top: +x is to the right
    if abs(x) < 1e-6:
        return "center"
    return "left" if x > 0 else "right"


def _vertical_alignment(angle: float) -> str:
    y = np.cos(angle)
    if abs(y) < 1e-6:
        return "center"
    return "bottom" if y > 0 else "top"


def build_panel(platform: str) -> Any:
    """One platform's radar chart, alone on its own canvas.

    Nothing but the chart: no overall title, no panel title, no tier legend,
    no scenario rules, no footnote. The platform is carried by the file name
    and by the colour, and the surrounding text belongs to the manuscript
    caption rather than to the artwork.
    """
    _validate()
    apply_style()
    import matplotlib.pyplot as plt

    plt.rcParams["savefig.pad_inches"] = 0.05

    style_key = dict((name, key) for name, key in PANELS)[platform]
    angles = np.linspace(0.0, 2.0 * np.pi, len(KPIS), endpoint=False)

    fig = plt.figure(figsize=(PANEL_FIG_W, PANEL_FIG_H))
    half = PANEL_DIAMETER / 2.0
    rect = (
        (PANEL_FIG_W / 2.0 - half) / PANEL_FIG_W,
        (PANEL_FIG_H / 2.0 - half) / PANEL_FIG_H,
        PANEL_DIAMETER / PANEL_FIG_W,
        PANEL_DIAMETER / PANEL_FIG_H,
    )
    ax = fig.add_axes(rect, projection="polar")
    _draw_panel(ax, platform, platform_style(style_key).color, angles)
    return fig


def build_figure() -> Any:
    """Assemble the three-panel composite, with its title and supporting text."""
    _validate()
    apply_style()
    import matplotlib.pyplot as plt

    angles = np.linspace(0.0, 2.0 * np.pi, len(KPIS), endpoint=False)

    # A little more margin than the shared default: the outermost axis labels
    # sit outside their axes, so a 0.02 in pad leaves a dagger almost touching
    # the page edge.
    plt.rcParams["savefig.pad_inches"] = 0.05

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    half = PANEL_DIAMETER / 2.0
    for center_x, (platform, style_key) in zip(PANEL_CENTERS_X, PANELS, strict=True):
        rect = (
            (center_x - half) / FIG_W,
            (PANEL_CENTER_Y - half) / FIG_H,
            PANEL_DIAMETER / FIG_W,
            PANEL_DIAMETER / FIG_H,
        )
        ax = fig.add_axes(rect, projection="polar")
        _draw_panel(ax, platform, platform_style(style_key).color, angles)
        fig.text(
            center_x / FIG_W,
            Y_PANEL_TITLE / FIG_H,
            platform,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=platform_style(style_key).color,
        )

    fig.text(
        0.5,
        Y_SUPTITLE / FIG_H,
        SUPTITLE,
        ha="center",
        va="bottom",
        fontsize=10.0,
        fontweight="bold",
    )

    legend = "    ".join(f"{letter} {word}" for letter, word in TIER_WORDS)
    fig.text(
        0.5,
        Y_TIER_LEGEND / FIG_H,
        legend,
        ha="center",
        va="baseline",
        fontsize=7.0,
        color=TEXT_COLOR,
    )

    for y, rule in zip(Y_RULES, SCENARIO_RULES, strict=True):
        fig.text(0.5, y / FIG_H, rule, ha="center", va="baseline", fontsize=7.0, color=TEXT_COLOR)

    fig.text(
        0.5, Y_FOOTNOTE / FIG_H, FOOTNOTE, ha="center", va="baseline", fontsize=6.2, color="0.4"
    )
    fig.text(
        0.5,
        Y_QUALIFICATION / FIG_H,
        QUALIFICATION,
        ha="center",
        va="baseline",
        fontsize=6.2,
        color="0.4",
    )

    return fig


# ---------------------------------------------------------------------------
# Ring layout
#
# The same six axes and the same five tiers, re-housed: the chart proper sits
# in an inner circle, and the axis names move out into an outer annulus, curved
# along the band and separated by radial rules. Nothing about the data changes
# -- radii still come from ``PLATFORM_TIERS`` through ``TIER_VALUES``, in the
# same clockwise order, on the same 1-to-5 scale -- so a ring panel and a plain
# panel are the same chart in two housings.
#
# It is drawn in one cartesian axes rather than a polar one. Curved text has to
# be laid out character by character against measured font metrics, which needs
# a coordinate system where a point converts to a fixed distance; a polar axes
# gives no such thing.
# ---------------------------------------------------------------------------

#: One ring panel is square. The view spans [-RING_VIEW, RING_VIEW] in both
#: directions with an equal aspect, so one data unit is a fixed number of
#: inches and font metrics can be converted into arc length.
RING_FIG_IN = 2.30
RING_VIEW = 1.63

#: Radii, in units of the inner circle. The inner circle *is* the S ring, so a
#: top-tier vertex sits on it exactly, as it sits on the outer ring of the
#: plain panels.
R_INNER = 1.0
R_BAND0, R_BAND1 = 1.20, 1.60

#: Baseline radii for the two curved lines of a wrapped axis label.
R_LINE_OUTER, R_LINE_INNER = 1.475, 1.305

RING_LABEL_SIZE = 6.0
TIER_LETTER_SIZE = 5.2
SEPARATOR_COLOR = "0.35"

#: Data units per typographic point, fixed by the square canvas above.
UNITS_PER_POINT = (2.0 * RING_VIEW / RING_FIG_IN) / 72.0


def _tier_radius(value: float) -> float:
    """Tier value -> radius in the inner circle, on the plain panels' scale."""
    return (value - R_FLOOR) / (R_MAX - R_FLOOR) * R_INNER


def _axis_angles() -> np.ndarray:
    """The six axis directions as mathematical angles (CCW from +x).

    ``KPIS`` is ordered clockwise from the top, which is 90 degrees minus the
    clockwise offset.
    """
    step = 2.0 * np.pi / len(KPIS)
    return np.pi / 2.0 - np.arange(len(KPIS)) * step


def _advance_widths(text: str, size: float) -> list[float]:
    """Cumulative advance width, in points, of every prefix of ``text``.

    Measured from the font itself rather than from a renderer, so the layout is
    identical in every backend and every output format. A trailing sentinel
    glyph is appended before measuring because an ink-extent measurement gives
    a trailing space no width, which would bunch the words of a label together.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    prop = FontProperties(size=size)
    sentinel = TextPath((0.0, 0.0), "M", prop=prop).get_extents().x1
    widths = [0.0]
    for i in range(1, len(text) + 1):
        path = TextPath((0.0, 0.0), text[:i] + "M", prop=prop)
        widths.append(path.get_extents().x1 - sentinel)
    return widths


def _curved_text(
    ax: Any, text: str, *, center_angle: float, radius: float, size: float, color: str
) -> float:
    """Set ``text`` along the arc at ``radius``, centred on ``center_angle``.

    Returns the arc the string occupies, in radians, so the caller can check it
    against the width of its segment.

    Text on the lower half of the ring is flipped and its characters reversed,
    so every label reads left to right the right way up instead of three of the
    six standing on their heads.
    """
    widths = _advance_widths(text, size)
    total = widths[-1] * UNITS_PER_POINT
    span = total / radius
    flipped = np.sin(center_angle) < 0.0

    start = center_angle + span / 2.0 if not flipped else center_angle - span / 2.0
    for i, char in enumerate(text):
        if char == " ":
            continue
        offset = (widths[i] + widths[i + 1]) / 2.0 * UNITS_PER_POINT / radius
        angle = start - offset if not flipped else start + offset
        rotation = np.degrees(angle) + (90.0 if flipped else -90.0)
        ax.text(
            radius * np.cos(angle),
            radius * np.sin(angle),
            char,
            rotation=rotation,
            rotation_mode="anchor",
            ha="center",
            va="center",
            fontsize=size,
            color=color,
        )
    return span


def _draw_ring(ax: Any, platform: str, color: str) -> None:
    from matplotlib.patches import Circle

    values = tier_radii(platform)
    angles = _axis_angles()
    tiers = [float(v) for v in sorted(TIER_VALUES.values())]

    ax.set_xlim(-RING_VIEW, RING_VIEW)
    ax.set_ylim(-RING_VIEW, RING_VIEW)
    ax.set_aspect("equal")
    ax.axis("off")

    for radius in (R_BAND0, R_BAND1):
        ax.add_patch(
            Circle((0.0, 0.0), radius, fill=False, edgecolor=SEPARATOR_COLOR, linewidth=0.8)
        )
    ax.add_patch(Circle((0.0, 0.0), R_INNER, fill=False, edgecolor="0.45", linewidth=0.7))

    # Radial rules between segments, on the bisectors, so each axis name owns a
    # visibly bounded sixth of the band.
    step = 2.0 * np.pi / len(KPIS)
    for angle in angles + step / 2.0:
        ax.plot(
            [R_BAND0 * np.cos(angle), R_BAND1 * np.cos(angle)],
            [R_BAND0 * np.sin(angle), R_BAND1 * np.sin(angle)],
            color=SEPARATOR_COLOR,
            linewidth=1.0,
            solid_capstyle="butt",
        )

    # Faint tier rings. The reference layout has none, but a hexagon read off
    # bare spokes forces the eye to interpolate; these are light enough to sit
    # under the polygon and still let a vertex be read off.
    for tier in tiers[:-1]:  # the S ring is the inner circle itself
        ax.add_patch(
            Circle(
                (0.0, 0.0),
                _tier_radius(tier),
                fill=False,
                edgecolor="0.88",
                linewidth=0.4,
            )
        )

    for angle in angles:
        ax.plot(
            [0.0, R_INNER * np.cos(angle)],
            [0.0, R_INNER * np.sin(angle)],
            color=GRID_COLOR,
            linewidth=0.5,
        )
        # Graduations at the five tier positions, across each spoke.
        normal = np.array([-np.sin(angle), np.cos(angle)])
        for tier in tiers:
            point = _tier_radius(tier) * np.array([np.cos(angle), np.sin(angle)])
            ends = np.array([point - 0.028 * normal, point + 0.028 * normal])
            ax.plot(ends[:, 0], ends[:, 1], color="0.55", linewidth=0.5)

    radii = np.array([_tier_radius(v) for v in values])
    closed_r = np.concatenate([radii, radii[:1]])
    closed_a = np.concatenate([angles, angles[:1]])
    assert closed_r[-1] == closed_r[0], "polygon does not close on its first value"
    xs, ys = closed_r * np.cos(closed_a), closed_r * np.sin(closed_a)

    ax.fill(xs, ys, color=color, alpha=0.18, linewidth=0.0, zorder=2)
    ax.plot(xs, ys, color=color, linewidth=1.8, solid_joinstyle="round", zorder=3)
    ax.plot(
        xs[:-1],
        ys[:-1],
        linestyle="none",
        marker="o",
        markersize=3.8,
        color=color,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=4,
    )

    # Tier letters down the top spoke, outermost first, as the reference sets
    # them: the scale is read off one axis rather than repeated on all six.
    for letter, _ in reversed(TIER_WORDS):
        text = ax.text(
            # Clear of a vertex marker sitting on the same spoke.
            -0.058,
            _tier_radius(float(TIER_VALUES[letter])),
            letter,
            ha="right",
            va="center",
            fontsize=TIER_LETTER_SIZE,
            color=TEXT_COLOR,
            zorder=6,
        )
        text.set_path_effects([withStroke(linewidth=1.6, foreground="white")])

    segment = 2.0 * np.pi / len(KPIS)
    for angle, kpi in zip(angles, KPIS, strict=True):
        lines = KPI_WRAPPED[kpi].split("\n")
        assert len(lines) == 2, f"{kpi!r} must wrap onto exactly two lines"
        flipped = np.sin(angle) < 0.0
        # The first line goes on whichever side of the band is "up" for this
        # label: outward on the top half, inward on the flipped bottom half.
        first, second = (R_LINE_INNER, R_LINE_OUTER) if flipped else (R_LINE_OUTER, R_LINE_INNER)
        for line, radius in ((lines[0], first), (lines[1], second)):
            span = _curved_text(
                ax,
                line,
                center_angle=angle,
                radius=radius,
                size=RING_LABEL_SIZE,
                color=TEXT_COLOR,
            )
            assert span <= segment, (
                f"{line!r} spans {np.degrees(span):.1f} deg of a "
                f"{np.degrees(segment):.0f} deg segment and would run into its neighbour"
            )


def build_ring(platform: str) -> Any:
    """One platform's chart in the ring housing, alone on a square canvas."""
    _validate()
    apply_style()
    import matplotlib.pyplot as plt

    plt.rcParams["savefig.pad_inches"] = 0.02

    style_key = dict(PANELS)[platform]
    fig = plt.figure(figsize=(RING_FIG_IN, RING_FIG_IN))
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    _draw_ring(ax, platform, platform_style(style_key).color)
    return fig


def assert_nothing_is_clipped(fig: Any) -> None:
    """Check that the ``bbox_inches="tight"`` crop keeps every piece of text.

    The axis labels are drawn with ``clip_on=False`` outside their axes, which
    is exactly the case a tight crop can get wrong: an artist the bbox
    calculation misses is silently sliced off at the page edge. Compare each
    text's own extent against the bbox that will be saved, and refuse to write
    a figure whose labels do not fit inside it.
    """
    renderer = fig.canvas.get_renderer()
    saved = fig.get_tightbbox(renderer)
    texts = list(fig.texts)
    for ax in fig.axes:
        texts.extend(ax.texts)
        # Tick labels only where the axis is actually shown: the ring layout
        # turns its cartesian axes off, and its hidden default tick labels
        # would otherwise be checked as if they were drawn.
        if getattr(ax, "axison", True):
            texts.extend(ax.get_xticklabels())
            texts.extend(ax.get_yticklabels())
    for text in texts:
        if not text.get_text() or not text.get_visible():
            continue
        extent = text.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
        assert (
            extent.x0 >= saved.x0 - 1e-3
            and extent.x1 <= saved.x1 + 1e-3
            and extent.y0 >= saved.y0 - 1e-3
            and extent.y1 <= saved.y1 + 1e-3
        ), f"the tight crop would clip {text.get_text()!r}"


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO / "figures",
        help="directory to write the figure into (default: figures/)",
    )
    parser.add_argument("--formats", nargs="+", default=["pdf", "svg", "png"])
    parser.add_argument("--dpi", type=int, default=600, help="raster DPI (>= 300 required)")
    parser.add_argument(
        "--ring",
        action="store_true",
        help="instead write the ring version: chart in an inner circle, axis names in an "
        "outer annulus",
    )
    parser.add_argument(
        "--composite",
        action="store_true",
        help="instead write the single three-panel figure with title and supporting text",
    )
    args = parser.parse_args(argv)

    assert args.dpi >= 300, "the PNG deliverable must be at least 300 dpi"

    import matplotlib.pyplot as plt

    figures: list[tuple[str, Any]] = []
    if args.composite:
        figures.append((STEM, build_figure()))
    elif args.ring:
        for platform, style_key in PANELS:
            figures.append((f"{STEM}_ring_{style_key}", build_ring(platform)))
    else:
        for platform, style_key in PANELS:
            figures.append((f"{STEM}_{style_key}", build_panel(platform)))

    paths: list[Path] = []
    crops: list[tuple[float, float]] = []
    for stem, fig in figures:
        fig.canvas.draw()
        assert_nothing_is_clipped(fig)
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        crops.append((round(box.width, 4), round(box.height, 4)))
        paths.extend(save_figure(fig, args.output, stem, formats=tuple(args.formats), dpi=args.dpi))
        plt.close(fig)

    if not args.composite:
        assert len(set(crops)) == 1, (
            f"the panels crop to different sizes {sorted(set(crops))}; placed side by side "
            "they would render at different scales"
        )
        w, h = crops[0]
        print(f"all panels crop identically: {w:.2f} x {h:.2f} in ({w * 25.4:.1f} mm wide)")

    for platform in PLATFORM_TIERS:
        drawn = dict(zip(KPIS, tier_radii(platform), strict=True))
        print(f"{platform}: " + ", ".join(f"{k}={int(v)}" for k, v in drawn.items()))
    print("tight crop verified: no text falls outside the saved bounding box")
    for path in paths:
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

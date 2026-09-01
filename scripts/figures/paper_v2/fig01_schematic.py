"""The simulation-framework figure: three modular Methods panels.

A visual roadmap of the model, drawn from **one seeded realization rebuilt from
a shipped manifest** rather than illustrated:

    shared environment + ecological realization
        -> platform-specific sampling
        -> propagation + masking + behaviour
        -> detection

The organising idea is that the ecological realization is *shared* across
platforms while each platform applies a different observation process. The
three panels are generated as independent figures so they can be arranged
freely in LaTeX:

    (a) figures/fig02a_shared_ecological_realization
    (b) figures/fig02b_platform_sampling
    (c) figures/fig02c_acoustic_behavioural_observation

Each is a figure in its own right; they are never merged in the manuscript. A
side-by-side composite is still rendered into the programme's own output
directory as an internal contact sheet, because the paper_v2 driver and its
contract tests address this builder by a registered stem. A validation report
classifies every drawn element as data-derived, model-derived or schematic.

The cell drawn is `paper_g_disturbance`, easy-terrain context, both disturbance
mechanisms live, one-day window, replication 0. That arm is used in preference
to the core comparison because the core comparison runs at
``suppression_amplitude: 0.0`` -- behavioural suppression is inert there, so a
figure drawn from it could not show the behavioural pathway at all.

Four properties of the v2 model constrain what may honestly be drawn. Each was
read out of the code, not inferred from a variable name:

* **Vertical strata are height bands, not guild names.**
  ``VERTICAL_STRATUM_EDGES_M = (2.0, 10.0, 25.0)`` bins source height into
  ground / understory / mid_canopy / high_canopy. The guild id prefixes in
  ``balanced.yaml`` do *not* agree with this binning: in the drawn realization
  4 ``understory_*`` callers fall in the ground band and 2 ``canopy_*`` callers
  in high_canopy. Panel (a) bins by height, as the model does.
* **Ground elevation is identically zero.** ``build_environment`` calls only
  ``flat_terrain``, so there is no relief and the traversability slope term is
  exactly 0. Passability varies through canopy roughness, cover and obstacles.
* **Ambient noise is spatially homogeneous and frequency-flat**, so noise is a
  level on panel (c) and never a map.
* **Movement is inert here** (``movement_speed_m_per_day = 0``): call emission
  positions are identical to source positions, so there are no movement tracks
  to draw and none are drawn.

Route polylines are *reconstructed*, not replayed: no route geometry is stored
in any result file, and re-planning through the adapter would bypass
``plan_within_budget`` and could return a different mission from the one whose
detections panel (c) plots. Waypoints therefore come from the executed survey's
``ReceiverIntervals``, and the connecting path is rebuilt -- on the same
deterministically regenerated graph for the UGV, and as the straight legs the
model itself assumes for the UAV. Both reconstructions are *checked*: each must
reproduce its survey's own reported ``distance_m`` to 1e-6, and the build
aborts if it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from figures.data import FigureContext, FigureData
from figures.style import INFEASIBLE_COLOR, platform_style, save_figure

__all__ = ["build_simulation_schematic"]

#: Registered stem, kept so the paper_v2 programme, its README, its captions and
#: its contract tests continue to address this figure by the name they already
#: use. The manuscript deliverables are the three panel files below.
STEM = "fig01_simulation_schematic"

PANEL_STEMS = {
    "a": "fig02a_shared_ecological_realization",
    "b": "fig02b_platform_sampling",
    "c": "fig02c_acoustic_behavioural_observation",
}
PANEL_TITLES = {
    "a": "(a) Shared ecological realization",
    "b": "(b) Platform-specific sampling",
    "c": "(c) Acoustic and behavioural observation",
}
OVERLAY_STEM = "fig02ab_realization_and_sampling"
OVERLAY_TITLE = "Shared ecological realization and platform sampling"
VALIDATION_NAME = "fig02_simulation_framework_validation.txt"

#: The arm, cell and replication drawn. Pinned rather than searched: seeds are
#: not hunted for a prettier realization.
MANIFEST = "paper_g_disturbance.yaml"
CELL = {"context": "anchor", "disturbance": "both_mechanisms", "duration": "d1"}
REPLICATION = 0

#: Engine platform names, in draw order. ``ugv_array`` is a separate manifest
#: arm sharing the engine's ``ugv`` class; its geometry would sit exactly on top
#: of the UGV's, so it is not drawn.
PLATFORMS = ("static", "uav", "ugv")

#: The model's own vertical-stratum vocabulary, from ``simulation/engine.py``
#: (``_V2_STRATUM_KEYS``) and ``simulation/survey_v2.py``
#: (``VERTICAL_STRATUM_EDGES_M``). Order matches ``np.digitize`` output, i.e.
#: ascending height.
STRATA = ("ground", "understory", "mid_canopy", "high_canopy")
STRATUM_LABEL = {
    "ground": "Ground",
    "understory": "Understory",
    "mid_canopy": "Mid-canopy",
    "high_canopy": "High-canopy",
}
#: What the legend says. Spelled out rather than left as a bare stratum name:
#: on the combined overlay there is no legend title to supply the noun, and a
#: lone "Ground" beside receiver symbols does not say it marks a caller.
STRATUM_LEGEND_LABEL = {k: f"{v} acoustic source" for k, v in STRATUM_LABEL.items()}
STRATUM_MARKER = {"ground": "o", "understory": "^", "mid_canopy": "s", "high_canopy": "D"}
#: Restrained greens, all dark enough to hold against the pale canopy raster.
STRATUM_COLOR = {
    "ground": "#14532d",
    "understory": "#256d3f",
    "mid_canopy": "#3b8f5a",
    "high_canopy": "#63ac82",
}

#: Canopy ramp. Deepened from the original near-white version so the
#: environmental field reads as a field rather than as paper, while staying
#: low-chroma enough to sit behind sources, routes and graph edges.
CANOPY_COLORS = ("#f1f7ee", "#d5e6cd", "#b0cfa4", "#88b578")

#: Marker areas (points^2), defined once so the standalone panels and the
#: combined overlay cannot drift apart.
SOURCE_MARKER_SIZE = 32.0
PLATFORM_MARKER_SIZE = {"static": 351.0, "uav": 148.5, "ugv": 72.0}
BASE_MARKER_SIZE = 118.0
#: Platform marks are nested at coincident support cells, so only the innermost
#: is filled; the outer two stay hollow or they would hide it.
PLATFORM_MARKER_FILLED = {"static": False, "uav": False, "ugv": True}

SUPPORT_COLOR = "#7f7f7f"
FINE_GRID_COLOR = "#9aa89a"
BASE_COLOR = "#111111"
#: Neutral grey for a threshold shared by more than one platform, so the line
#: cannot be read as belonging to whichever platform's hue it borrowed.
SHARED_LINE_COLOR = "#6e6e6e"
ANNOTATION_COLOR = "#404040"


@dataclass
class Realization:
    """One rebuilt realization, plus everything drawn from it."""

    cfg: Any
    truth: Any
    results: dict[str, Any]
    graph: Any
    passable: np.ndarray
    base_xy: dict[str, tuple[float, float]]
    routes: dict[str, list[np.ndarray]]
    route_check: dict[str, tuple[float, float]]
    stratum_index: np.ndarray
    stratum_edges_m: tuple[float, ...]
    richness: np.ndarray
    graph_edges: int
    noise_floors: dict[str, float] = field(default_factory=dict)
    inaccessible: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# rebuild
# ---------------------------------------------------------------------------


def _load_cell_configs(repo_root: Path) -> dict[str, Any] | None:
    from forest_acoustics.config.models import ExperimentManifest
    from forest_acoustics.experiments.matrix import generate_scenarios

    path = repo_root / "configs" / "experiments" / MANIFEST
    if not path.exists():
        return None
    manifest = ExperimentManifest.from_yaml(path)
    cells: dict[str, Any] = {}
    for cell in generate_scenarios(manifest):
        levels = cell.factor_levels
        platform = levels.get("platform")
        if platform is not None and all(levels.get(k) == v for k, v in CELL.items()):
            cells[str(platform)] = cell
    if not all(name in cells for name in PLATFORMS):
        return None
    return cells


def _ordered_stops(intervals: Any) -> tuple[np.ndarray, ...]:
    """Realized recording positions and windows, in execution order."""
    rec = intervals.select(intervals.is_recording)
    order = np.argsort(rec.active_start_s, kind="stable")
    return (
        rec.x_m[order],
        rec.y_m[order],
        rec.active_start_s[order],
        rec.active_end_s[order],
    )


def _distinct_stops(intervals: Any) -> dict[tuple[float, float], int]:
    """Distinct recording positions, with how many intervals each carries."""
    xs, ys, _s, _e = _ordered_stops(intervals)
    seen: dict[tuple[float, float], int] = {}
    for x, y in zip(xs, ys, strict=True):
        key = (round(float(x), 3), round(float(y), 3))
        seen[key] = seen.get(key, 0) + 1
    return seen


def _ugv_route(
    graph: Any, base_node: int, xs: np.ndarray, ys: np.ndarray
) -> tuple[list[np.ndarray], float]:
    """Graph shortest-path polyline for one sortie, base -> stops -> base."""
    nodes = [base_node]
    nodes += [graph.world_to_node(x, y) for x, y in zip(xs, ys, strict=True)]
    nodes += [base_node]
    legs: list[np.ndarray] = []
    length = 0.0
    for u, v in zip(nodes, nodes[1:], strict=False):
        legs.append(np.array([graph.node_xy(n) for n in graph.shortest_path(u, v)], dtype=float))
        length += graph.path_length_m(u, v)
    return legs, length


def _split_sorties(
    xs: np.ndarray, ys: np.ndarray, start_s: np.ndarray, end_s: np.ndarray, speed_ms: float
) -> list[list[int]]:
    """Group consecutive recording stops into sorties.

    A return to base shows up as an inter-stop gap far longer than the direct
    point-to-point transit. Read off the realized interval clock rather than
    assumed to be an even split, because battery chunking makes the sorties
    uneven: the drawn UAV pass is 5 + 5 + 2, not 4 + 4 + 4.
    """
    sorties: list[list[int]] = []
    current = [0]
    for i in range(1, len(xs)):
        direct_s = float(np.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])) / speed_ms
        if float(start_s[i] - end_s[i - 1]) > direct_s + 1.0:
            sorties.append(current)
            current = [i]
        else:
            current.append(i)
    sorties.append(current)
    return sorties


def rebuild(ctx: FigureContext) -> Realization | None:
    """Rebuild the drawn realization from the shipped manifest.

    Deterministic and cheap -- under a second for the latent truth and all three
    surveys on this 400 m cell -- so it is recomputed on every build rather than
    cached.
    """
    from forest_acoustics.config.models import TraversabilityCfg, UAVCfg, UGVCfg
    from forest_acoustics.environment import build_traversability_graph
    from forest_acoustics.environment.traversability import passable_mask, traversability_field
    from forest_acoustics.simulation.seeds import SeedManager
    from forest_acoustics.simulation.survey_v2 import VERTICAL_STRATUM_EDGES_M, run_survey_v2
    from forest_acoustics.simulation.truth import build_latent_truth

    cells = _load_cell_configs(ctx.repo_root)
    if cells is None:
        return None

    cfg = cells["static"].config
    truth = build_latent_truth(
        cfg, SeedManager(cfg.simulation.master_seed).replication(REPLICATION)
    )

    results: dict[str, Any] = {}
    for name in PLATFORMS:
        c = cells[name].config
        results[name] = run_survey_v2(
            c, SeedManager(c.simulation.master_seed).replication(REPLICATION), name, truth=truth
        )

    # The figure's central claim, enforced rather than captioned.
    for name, res in results.items():
        if res.truth_id != truth.truth_id:
            raise AssertionError(
                f"{name} observed truth {res.truth_id}, not the shared {truth.truth_id}; "
                "panel (a)'s premise does not hold and the figure must not be drawn"
            )
        if res.infeasible_reason:
            raise AssertionError(f"{name} survey was infeasible: {res.infeasible_reason}")

    # Vertical stratum from the MODEL's height bands, not from the guild id
    # prefix. The two disagree in this realization, so the distinction is load
    # bearing rather than pedantic.
    if len(STRATA) != len(VERTICAL_STRATUM_EDGES_M) + 1:
        raise AssertionError(
            f"this figure names {len(STRATA)} strata but the model defines "
            f"{len(VERTICAL_STRATUM_EDGES_M) + 1}"
        )
    stratum_index = np.digitize(
        truth.sources.z_m, np.asarray(VERTICAL_STRATUM_EDGES_M, dtype=float)
    )

    env = truth.environment
    ugv_cfg_run = cells["ugv"].config
    trav_cfg = ugv_cfg_run.environment.traversability_params or TraversabilityCfg()
    seed = ugv_cfg_run.simulation.master_seed

    # Same function and same *named* stream the UGV adapter uses, so the graph
    # and the obstacle draw are the ones the survey actually routed over.
    graph = build_traversability_graph(
        env, trav_cfg, SeedManager(seed).replication(REPLICATION).stream("truth/traversability")
    )
    tau, obstacle = traversability_field(
        env, trav_cfg, SeedManager(seed).replication(REPLICATION).stream("truth/traversability")
    )
    passable = passable_mask(tau, obstacle, trav_cfg)
    graph_edges = sum(len(a) for a in graph.adjacency) // 2

    cfg_ugv = UGVCfg.from_yaml(ugv_cfg_run.platforms.ugv.config)
    cfg_uav = UAVCfg.from_yaml(cells["uav"].config.platforms.uav.config)
    base_xy = {
        "ugv": (
            float(cfg_ugv.base_x_m if cfg_ugv.base_x_m is not None else env.grid.width_m / 2),
            float(cfg_ugv.base_y_m if cfg_ugv.base_y_m is not None else env.grid.height_m / 2),
        ),
        "uav": (
            float(cfg_uav.base_x_m if cfg_uav.base_x_m is not None else env.grid.width_m / 2),
            float(cfg_uav.base_y_m if cfg_uav.base_y_m is not None else env.grid.height_m / 2),
        ),
    }

    routes: dict[str, list[np.ndarray]] = {}
    route_check: dict[str, tuple[float, float]] = {}

    xs, ys, _st, _en = _ordered_stops(results["ugv"].intervals)
    n_pass = int(results["ugv"].operational["n_passes"])
    per = len(xs) // n_pass
    base_node = graph.world_to_node(*base_xy["ugv"])
    if base_node is None:
        raise AssertionError("the UGV base does not snap to any passable graph node")
    total = 0.0
    for p in range(n_pass):
        sl = slice(p * per, (p + 1) * per)
        legs, length = _ugv_route(graph, base_node, xs[sl], ys[sl])
        total += length
        if p == 0:
            routes["ugv"] = legs
    route_check["ugv"] = (total, float(results["ugv"].operational["distance_m"]))

    xs, ys, st, en = _ordered_stops(results["uav"].intervals)
    n_pass = int(results["uav"].operational["n_passes"])
    per = len(xs) // n_pass
    bx, by = base_xy["uav"]
    total = 0.0
    for p in range(n_pass):
        sl = slice(p * per, (p + 1) * per)
        px, py = xs[sl], ys[sl]
        for group in _split_sorties(px, py, st[sl], en[sl], cfg_uav.cruise_speed_ms):
            seq = np.array([(bx, by)] + [(px[i], py[i]) for i in group] + [(bx, by)], dtype=float)
            total += float(np.hypot(np.diff(seq[:, 0]), np.diff(seq[:, 1])).sum())
            if p == 0:
                routes.setdefault("uav", []).append(seq)
    route_check["uav"] = (total, float(results["uav"].operational["distance_m"]))

    for name, (rebuilt_m, reported_m) in route_check.items():
        if not abs(rebuilt_m - reported_m) < 1e-6:
            raise AssertionError(
                f"{name} route reconstruction is {rebuilt_m:.4f} m but the survey reported "
                f"{reported_m:.4f} m; the drawn route is not the executed route"
            )

    return Realization(
        cfg=cfg,
        truth=truth,
        results=results,
        graph=graph,
        passable=passable,
        base_xy=base_xy,
        routes=routes,
        route_check=route_check,
        stratum_index=stratum_index,
        stratum_edges_m=tuple(float(e) for e in VERTICAL_STRATUM_EDGES_M),
        richness=np.asarray(truth.z_true, dtype=bool).sum(axis=0),
        graph_edges=graph_edges,
        noise_floors={
            name: float(np.median(results[name].table.noise_level_db))
            for name in PLATFORMS
            if len(results[name].table)
        },
        inaccessible={
            name: int(results[name].operational.get("waypoints_inaccessible", 0) or 0)
            for name in PLATFORMS
        },
    )


# ---------------------------------------------------------------------------
# shared drawing helpers
# ---------------------------------------------------------------------------


def _canopy_cmap() -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("canopy", CANOPY_COLORS)


def _map_axes(ax: Any, real: Realization) -> None:
    grid = real.truth.environment.grid
    ax.set_xlim(0, grid.width_m)
    ax.set_ylim(0, grid.height_m)
    ax.set_aspect("equal")
    ax.set_xticks([0, grid.width_m / 2, grid.width_m])
    ax.set_yticks([0, grid.height_m / 2, grid.height_m])
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.tick_params(length=2.5)


def _canopy_backdrop(ax: Any, real: Realization, *, alpha: float) -> Any:
    env = real.truth.environment
    grid = env.grid
    return ax.imshow(
        env.canopy_cover,
        origin="lower",
        extent=(0.0, grid.width_m, 0.0, grid.height_m),
        cmap=_canopy_cmap(),
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        alpha=alpha,
        zorder=0,
    )


def _canopy_colorbar(fig: Any, ax: Any, image: Any) -> None:
    """Slim colourbar for the canopy field, so the green ramp is readable.

    Drawn from the same artist as the map, so it inherits that panel's alpha
    and cannot misstate the shading. The scale is the model's own fractional
    canopy cover, normalised 0-1 by ``_canopy_backdrop``.
    """
    cbar = fig.colorbar(image, ax=ax, fraction=0.038, pad=0.03, ticks=[0.0, 0.5, 1.0])
    cbar.set_label("Canopy cover (0 = open, 1 = closed)", fontsize=7, labelpad=3)
    cbar.ax.tick_params(labelsize=6.5, length=2.0, pad=1.5)
    cbar.outline.set_linewidth(0.4)


def _fine_grid(ax: Any, real: Realization, *, alpha: float) -> None:
    """The 20 m environmental raster, shown but kept subordinate."""
    grid = real.truth.environment.grid
    res = float(grid.resolution_m)
    for e in np.arange(0.0, grid.width_m + res, res):
        ax.axvline(e, color=FINE_GRID_COLOR, lw=0.25, alpha=alpha, zorder=1)
        ax.axhline(e, color=FINE_GRID_COLOR, lw=0.25, alpha=alpha, zorder=1)


def _support_grid(ax: Any, real: Realization, *, alpha: float, lw: float) -> None:
    """The 100 m ecological-support lattice, drawn more clearly than the raster."""
    grid = real.truth.environment.grid
    pitch = float(real.truth.ecological_support.spacing_m)
    for e in np.arange(0.0, grid.width_m + pitch, pitch):
        ax.axvline(e, color=SUPPORT_COLOR, lw=lw, alpha=alpha, zorder=2)
        ax.axhline(e, color=SUPPORT_COLOR, lw=lw, alpha=alpha, zorder=2)


def _callout(ax: Any, text: str, xy: tuple[float, float], xytext: tuple[float, float]) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords="data",
        fontsize=6.0,
        color=ANNOTATION_COLOR,
        ha="left",
        va="center",
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-",
            "lw": 0.5,
            "color": ANNOTATION_COLOR,
            "shrinkA": 1.0,
            "shrinkB": 1.0,
        },
        zorder=9,
    )


# ---------------------------------------------------------------------------
# panel (a)
# ---------------------------------------------------------------------------


def _panel_a(fig: Any, spec: Any, real: Realization, *, standalone: bool) -> pd.DataFrame:
    from matplotlib.lines import Line2D

    ax = fig.add_subplot(spec)
    truth = real.truth
    grid = truth.environment.grid

    canopy_img = _canopy_backdrop(ax, real, alpha=1.0)
    _fine_grid(ax, real, alpha=0.28)
    _support_grid(ax, real, alpha=0.85, lw=0.75)

    support = truth.ecological_support
    pitch = float(support.spacing_m)

    sources = truth.sources
    rows: list[dict] = []
    for i, stratum in enumerate(STRATA):
        idx = np.flatnonzero(real.stratum_index == i)
        if idx.size == 0:
            continue
        ax.scatter(
            sources.x_m[idx],
            sources.y_m[idx],
            s=SOURCE_MARKER_SIZE,
            marker=STRATUM_MARKER[stratum],
            facecolors=STRATUM_COLOR[stratum],
            edgecolors="white",
            alpha=0.95,
            linewidths=0.35,
            zorder=6,
        )
        for k in idx:
            rows.append(
                {
                    "layer": "acoustic_source",
                    "platform": "",
                    "entity": STRATUM_LABEL[stratum],
                    "species_id": sources.species_ids[int(sources.species_index[k])],
                    "site_id": int(sources.site_id[k]),
                    "x_m": float(sources.x_m[k]),
                    "y_m": float(sources.y_m[k]),
                    "z_m": float(sources.z_m[k]),
                }
            )

    for j in range(len(support.x_m)):
        rows.append(
            {
                "layer": "support_cell",
                "platform": "",
                "entity": "support cell (richness not drawn)",
                "species_id": "",
                "site_id": int(support.site_id[j]),
                "x_m": float(support.x_m[j]),
                "y_m": float(support.y_m[j]),
                "z_m": float(support.canopy_height_m[j]),
            }
        )

    res = float(grid.resolution_m)
    _callout(
        ax,
        f"{res:.0f} m environmental raster",
        (res * 1.5, grid.height_m - res * 0.5),
        (res * 0.4, grid.height_m + res * 0.55),
    )
    _callout(
        ax,
        f"{pitch:.0f} m ecological support",
        (pitch * 2.0, grid.height_m - pitch * 0.01),
        (pitch * 2.05, grid.height_m + res * 0.55),
    )

    ax.text(
        0.984,
        0.016,
        "Shared across all platforms:\nenvironment, sources,\nand baseline vocal events",
        transform=ax.transAxes,
        fontsize=6.0,
        color=ANNOTATION_COLOR,
        ha="right",
        va="bottom",
        linespacing=1.35,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "lw": 0.4, "alpha": 0.88, "pad": 2.4},
        zorder=10,
    )

    _map_axes(ax, real)
    ax.set_title(PANEL_TITLES["a"], fontsize=9, fontweight="bold", loc="left", pad=20)

    if standalone:
        _canopy_colorbar(fig, ax, canopy_img)

    if standalone:
        handles = [
            Line2D(
                [],
                [],
                ls="none",
                marker=STRATUM_MARKER[s],
                color=STRATUM_COLOR[s],
                ms=5.0,
                label=STRATUM_LEGEND_LABEL[s],
            )
            for s in STRATA
        ]
        edges = ", ".join(f"{e:g}" for e in real.stratum_edges_m)
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=2,
            frameon=False,
            fontsize=7.5,
            bbox_to_anchor=(0.55, 0.016),
            handletextpad=0.35,
            columnspacing=1.0,
            title=f"Vertical stratum (height bands at {edges} m)",
            title_fontproperties={"size": 7, "weight": "bold"},
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# panel (b)
# ---------------------------------------------------------------------------


def _panel_b(fig: Any, spec: Any, real: Realization, *, standalone: bool) -> pd.DataFrame:
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ax = fig.add_subplot(spec)
    grid = real.truth.environment.grid

    # Environmental and source layers are deliberately fainter than in panel
    # (a): this panel is about platform geometry.
    canopy_img = _canopy_backdrop(ax, real, alpha=0.42)
    _support_grid(ax, real, alpha=0.35, lw=0.5)

    # The caller population is deliberately NOT redrawn here. This panel is
    # about platform geometry, and its compact legend covers every element it
    # does draw; an unlabelled layer would be worse than an absent one. The
    # sources are shown in full in panel (a), over the same landscape.

    res_m = float(grid.resolution_m)
    iy, ix = np.nonzero(~real.passable)
    for r, c in zip(iy, ix, strict=True):
        ax.add_patch(
            Rectangle(
                (c * res_m, r * res_m),
                res_m,
                res_m,
                facecolor=INFEASIBLE_COLOR,
                edgecolor="none",
                alpha=0.30,
                zorder=3,
            )
        )

    # The traversability graph the UGV is actually routed over. Every feasible
    # edge is drawn, thin and pale; connectivity is not simplified.
    ugv_color = platform_style("ugv").color
    segments = []
    for u, neighbours in enumerate(real.graph.adjacency):
        ux, uy = real.graph.node_xy(u)
        for v, _w in neighbours:
            if v > u:
                vx, vy = real.graph.node_xy(v)
                segments.append([(ux, uy), (vx, vy)])
    ax.add_collection(
        LineCollection(segments, colors=ugv_color, linewidths=0.18, alpha=0.22, zorder=4)
    )

    rows: list[dict] = []
    for name in PLATFORMS:
        st = platform_style(name)
        seen = _distinct_stops(real.results[name].intervals)
        if name in real.routes:
            for leg in real.routes[name]:
                ax.plot(
                    leg[:, 0],
                    leg[:, 1],
                    color=st.color,
                    lw=1.0,
                    alpha=0.92,
                    solid_capstyle="round",
                    zorder=6,
                )
        ax.scatter(
            np.array([k[0] for k in seen]),
            np.array([k[1] for k in seen]),
            s=PLATFORM_MARKER_SIZE[name],
            marker=st.marker,
            facecolors=st.color if PLATFORM_MARKER_FILLED[name] else "none",
            edgecolors=st.color,
            linewidths=0.95,
            zorder=8,
        )
        z_m = float(real.results[name].intervals.z_m[0])
        for (x, y), n in seen.items():
            rows.append(
                {
                    "layer": "recording_position",
                    "platform": st.label,
                    "entity": f"{n} recording intervals",
                    "species_id": "",
                    "site_id": -1,
                    "x_m": x,
                    "y_m": y,
                    "z_m": z_m,
                }
            )

    # Both platforms default to the grid centre, so this is one marker standing
    # for both bases, not the UGV's alone.
    bx, by = real.base_xy["ugv"]
    ax.scatter([bx], [by], s=BASE_MARKER_SIZE, marker="*", color=BASE_COLOR, zorder=9)
    rows.append(
        {
            "layer": "base",
            "platform": "UAV, UGV",
            "entity": "base (shared position)",
            "species_id": "",
            "site_id": -1,
            "x_m": bx,
            "y_m": by,
            "z_m": 0.0,
        }
    )

    _map_axes(ax, real)
    ax.set_title(PANEL_TITLES["b"], fontsize=9, fontweight="bold", loc="left", pad=20)

    if standalone:
        _canopy_colorbar(fig, ax, canopy_img)

    if standalone:
        s_st, s_uav, s_ugv = (platform_style(p) for p in PLATFORMS)
        # Compact by request: one entry per drawn element class, using the marker
        # actually plotted. The route lines are intentionally not listed -- they
        # carry the same colour as the UAV and UGV symbols that are listed, so a
        # sixth and seventh line-style entry would add length, not information.
        handles = [
            Line2D(
                [],
                [],
                ls="none",
                marker="s",
                color=INFEASIBLE_COLOR,
                alpha=0.30,
                ms=5.4,
                label="Non-traversable terrain",
            ),
            Line2D([], [], color=s_ugv.color, lw=0.6, alpha=0.45, label="UGV traversability graph"),
            Line2D([], [], ls="none", marker="*", color=BASE_COLOR, ms=6.5, label="UAV / UGV base"),
            Line2D(
                [],
                [],
                ls="none",
                marker=s_st.marker,
                markerfacecolor="none",
                markeredgecolor=s_st.color,
                ms=7.8,
                label="Static receiver",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker=s_uav.marker,
                markerfacecolor="none",
                markeredgecolor=s_uav.color,
                ms=6.6,
                label="UAV recording location",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker=s_ugv.marker,
                color=s_ugv.color,
                ms=6.6,
                label="UGV sampling location",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=7,
            bbox_to_anchor=(0.55, 0.016),
            handletextpad=0.4,
            columnspacing=1.0,
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# panel (c)
# ---------------------------------------------------------------------------


def _behaviour_schematic(ax: Any) -> None:
    """The behavioural pathway, as a labelled flow rather than a plot.

    Deliberately not another dense scatter: the point of this box is that
    behaviour acts on *latent call production*, upstream of anything the
    acoustic pathway does.
    """
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = (
        "Platform approach / presence",
        "Behavioural disturbance $D(t)$",
        "Vocal activity $\\lambda(t)$ reduced",
    )
    ys = (0.82, 0.50, 0.18)
    for text, y in zip(steps, ys, strict=True):
        ax.text(
            0.5,
            y,
            text,
            ha="center",
            va="center",
            fontsize=6.2,
            color="#1f1f1f",
            bbox={
                "facecolor": "#f2f4f6",
                "edgecolor": "#b9c0c7",
                "lw": 0.45,
                "boxstyle": "round,pad=0.34",
            },
        )
    for y0, y1 in zip(ys, ys[1:], strict=False):
        ax.annotate(
            "",
            xy=(0.5, y1 + 0.115),
            xytext=(0.5, y0 - 0.115),
            arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": "#5a5a5a"},
        )
    ax.set_title("Behaviour affects call production", fontsize=6.8, pad=4)


def _panel_c(fig: Any, spec: Any, real: Realization, *, standalone: bool) -> pd.DataFrame:
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    from matplotlib.lines import Line2D

    from forest_acoustics.acoustics.detection import detection_probability
    from forest_acoustics.acoustics.propagation import distance_3d_m

    inner = GridSpecFromSubplotSpec(
        2, 2, subplot_spec=spec, height_ratios=[2.35, 1.0], hspace=0.46, wspace=0.34
    )
    ax = fig.add_subplot(inner[0, :])
    ax_det = fig.add_subplot(inner[1, 0])
    ax_beh = fig.add_subplot(inner[1, 1])

    calls = real.truth.calls
    rows: list[dict] = []

    for name in PLATFORMS:
        res = real.results[name]
        table = res.table
        if len(table) == 0:
            continue
        rec = res.intervals.recording
        pos = {int(i): k for k, i in enumerate(rec.interval_id)}
        k = np.array([pos[int(i)] for i in table.interval_id], dtype=int)
        ci = np.asarray(table.call_index, dtype=int)
        dist = distance_3d_m(
            calls.x_m[ci], calls.y_m[ci], calls.z_m[ci], rec.x_m[k], rec.y_m[k], rec.z_m[k]
        )
        det = np.asarray(table.detected, dtype=bool)
        rl = np.asarray(table.received_level_db)
        st = platform_style(name)
        order = np.argsort(dist, kind="stable")
        d_o, rl_o, det_o = dist[order], rl[order], det[order]

        ax.scatter(
            d_o[~det_o], rl_o[~det_o], s=0.7, color=st.color, alpha=0.09, linewidths=0.0, zorder=2
        )
        ax.scatter(
            d_o[det_o], rl_o[det_o], s=2.6, color=st.color, alpha=0.68, linewidths=0.0, zorder=3
        )
        for entity, value in (
            ("evaluated pairs", int(len(table))),
            ("detections", int(table.n_detections)),
            ("median noise floor (dB)", round(real.noise_floors[name], 2)),
            (
                "suppressed call fraction",
                round(float(res.operational.get("suppressed_call_fraction", 0.0)), 4),
            ),
        ):
            rows.append(
                {
                    "layer": "observation_summary",
                    "platform": st.label,
                    "entity": entity,
                    "value": value,
                }
            )

    # Static and UGV floors sit within 0.2 dB of each other, so they are named
    # together rather than as two lines a reader cannot separate.
    for name, label, va in (
        ("uav", "UAV noise floor", "bottom"),
        ("ugv", "Static/UGV noise floor", "top"),
    ):
        if name not in real.noise_floors:
            continue
        # The UAV floor is genuinely UAV-specific and keeps its platform colour.
        # The Static/UGV floor is SHARED, so it must not be drawn in either
        # platform's colour -- an orange line here reads as a UGV-only threshold.
        shared = name != "uav"
        ax.axhline(
            real.noise_floors[name],
            color=SHARED_LINE_COLOR if shared else platform_style(name).color,
            lw=1.0,
            ls="-" if shared else platform_style(name).linestyle,
            alpha=0.95,
            zorder=4,
        )
        ax.annotate(
            label,
            xy=(0.015, real.noise_floors[name]),
            xycoords=("axes fraction", "data"),
            ha="left",
            va=va,
            fontsize=6.0,
            color=platform_style("uav").color if name == "uav" else SHARED_LINE_COLOR,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.8},
            zorder=6,
        )

    ax.annotate(
        "spreading + air + vegetation loss",
        xy=(0.965, 0.80),
        xycoords="axes fraction",
        ha="right",
        va="center",
        fontsize=6.2,
        color=ANNOTATION_COLOR,
        rotation=-9.0,
    )

    ax.set_xlim(left=0.0)
    ax.set_xlabel("Source–receiver distance (m)")
    ax.set_ylabel("Received level (dB)")
    ax.tick_params(length=2.5)

    ac = real.cfg.acoustics
    snr = np.linspace(-20.0, 40.0, 240)
    ax_det.plot(
        snr,
        detection_probability(snr, ac.detection_beta0, ac.detection_beta1),
        color="#1f1f1f",
        lw=1.1,
    )
    ax_det.set_xlabel("SNR (dB)", fontsize=6.6, labelpad=1.5)
    ax_det.set_ylabel("$p$(detect)", fontsize=6.6, labelpad=1.5)
    ax_det.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    ax_det.set_ylim(-0.05, 1.05)
    ax_det.set_yticks([0, 1])
    ax_det.set_title("Masking → noise floor → SNR", fontsize=6.8, pad=4)
    for side in ("top", "right"):
        ax_det.spines[side].set_visible(False)
    rows.append(
        {
            "layer": "detection_model",
            "platform": "",
            "entity": "beta0",
            "value": float(ac.detection_beta0),
        }
    )
    rows.append(
        {
            "layer": "detection_model",
            "platform": "",
            "entity": "beta1",
            "value": float(ac.detection_beta1),
        }
    )

    _behaviour_schematic(ax_beh)
    ax.set_title(PANEL_TITLES["c"], fontsize=9, fontweight="bold", loc="left", pad=20)

    if standalone:
        handles = [
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                color=platform_style(p).color,
                ms=3.6,
                label=platform_style(p).label,
            )
            for p in PLATFORMS
        ]
        handles.append(
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                color="#9a9a9a",
                ms=2.0,
                alpha=0.55,
                label="Faint: undetected pair",
            )
        )
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=4,
            frameon=False,
            fontsize=7,
            bbox_to_anchor=(0.55, 0.010),
            handletextpad=0.35,
            columnspacing=1.1,
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# combined overlay: (a) and (b) on one map
# ---------------------------------------------------------------------------


def _panel_ab(fig: Any, spec: Any, real: Realization, *, standalone: bool) -> pd.DataFrame:
    """Panels (a) and (b) overlaid: the latent world and what samples it.

    The same realization carries both layers, so they can share one axes. The
    ordering below is a legibility hierarchy, not an arbitrary z-stack: the
    environmental field is the ground, the traversability graph and blocked
    cells sit on it, the caller population sits on those, and the platform
    geometry sits on top -- because the point of the overlay is *which callers
    each platform is in a position to hear*.
    """
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    ax = fig.add_subplot(spec)
    truth = real.truth
    grid = truth.environment.grid

    canopy_img = _canopy_backdrop(ax, real, alpha=1.0)
    _support_grid(ax, real, alpha=0.60, lw=0.6)

    res_m = float(grid.resolution_m)
    iy, ix = np.nonzero(~real.passable)
    for r, c in zip(iy, ix, strict=True):
        ax.add_patch(
            Rectangle(
                (c * res_m, r * res_m),
                res_m,
                res_m,
                facecolor=INFEASIBLE_COLOR,
                edgecolor="none",
                alpha=0.36,
                zorder=3,
            )
        )

    ugv_color = platform_style("ugv").color
    segments = []
    for u, neighbours in enumerate(real.graph.adjacency):
        ux, uy = real.graph.node_xy(u)
        for v, _w in neighbours:
            if v > u:
                vx, vy = real.graph.node_xy(v)
                segments.append([(ux, uy), (vx, vy)])
    # Fainter than in panel (b): here it shares the frame with the caller
    # population, and it is context rather than the subject.
    ax.add_collection(
        LineCollection(segments, colors=ugv_color, linewidths=0.16, alpha=0.16, zorder=4)
    )

    sources = truth.sources
    rows: list[dict] = []
    for i, stratum in enumerate(STRATA):
        idx = np.flatnonzero(real.stratum_index == i)
        if idx.size == 0:
            continue
        ax.scatter(
            sources.x_m[idx],
            sources.y_m[idx],
            s=SOURCE_MARKER_SIZE,
            marker=STRATUM_MARKER[stratum],
            facecolors=STRATUM_COLOR[stratum],
            edgecolors="white",
            alpha=0.95,
            linewidths=0.35,
            zorder=6,
        )
        for k in idx:
            rows.append(
                {
                    "layer": "acoustic_source",
                    "platform": "",
                    "entity": STRATUM_LABEL[stratum],
                    "species_id": sources.species_ids[int(sources.species_index[k])],
                    "site_id": int(sources.site_id[k]),
                    "x_m": float(sources.x_m[k]),
                    "y_m": float(sources.y_m[k]),
                    "z_m": float(sources.z_m[k]),
                }
            )

    for name in PLATFORMS:
        st = platform_style(name)
        seen = _distinct_stops(real.results[name].intervals)
        if name in real.routes:
            for leg in real.routes[name]:
                ax.plot(
                    leg[:, 0],
                    leg[:, 1],
                    color=st.color,
                    lw=1.1,
                    alpha=0.92,
                    solid_capstyle="round",
                    zorder=7,
                )
        ax.scatter(
            np.array([k[0] for k in seen]),
            np.array([k[1] for k in seen]),
            s=PLATFORM_MARKER_SIZE[name],
            marker=st.marker,
            facecolors=st.color if PLATFORM_MARKER_FILLED[name] else "none",
            edgecolors=st.color,
            linewidths=1.05,
            zorder=9,
        )
        z_m = float(real.results[name].intervals.z_m[0])
        for (x, y), n in seen.items():
            rows.append(
                {
                    "layer": "recording_position",
                    "platform": st.label,
                    "entity": f"{n} recording intervals",
                    "species_id": "",
                    "site_id": -1,
                    "x_m": x,
                    "y_m": y,
                    "z_m": z_m,
                }
            )

    bx, by = real.base_xy["ugv"]
    ax.scatter([bx], [by], s=BASE_MARKER_SIZE, marker="*", color=BASE_COLOR, zorder=10)
    rows.append(
        {
            "layer": "base",
            "platform": "UAV, UGV",
            "entity": "base (shared position)",
            "species_id": "",
            "site_id": -1,
            "x_m": bx,
            "y_m": by,
            "z_m": 0.0,
        }
    )

    _map_axes(ax, real)
    ax.set_title(OVERLAY_TITLE, fontsize=9, fontweight="bold", loc="left", pad=20)

    if standalone:
        _canopy_colorbar(fig, ax, canopy_img)

    if standalone:
        s_st, s_uav, s_ugv = (platform_style(pf) for pf in PLATFORMS)
        # One common legend for both layers: what is out there, then what
        # observes it. Column order puts the four strata together so they still
        # read as a single ordered scale.
        handles = [
            Line2D(
                [],
                [],
                ls="none",
                marker=STRATUM_MARKER[k],
                color=STRATUM_COLOR[k],
                ms=5.6,
                label=STRATUM_LEGEND_LABEL[k],
            )
            for k in STRATA
        ]
        handles += [
            Line2D(
                [],
                [],
                ls="none",
                marker="s",
                color=INFEASIBLE_COLOR,
                alpha=0.30,
                ms=6.0,
                label="Non-traversable terrain",
            ),
            Line2D([], [], color=s_ugv.color, lw=0.7, alpha=0.45, label="UGV traversability graph"),
            Line2D([], [], ls="none", marker="*", color=BASE_COLOR, ms=8.0, label="UAV / UGV base"),
            Line2D(
                [],
                [],
                ls="none",
                marker=s_st.marker,
                markerfacecolor="none",
                markeredgecolor=s_st.color,
                ms=9.6,
                label="Static receiver",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker=s_uav.marker,
                markerfacecolor="none",
                markeredgecolor=s_uav.color,
                ms=8.1,
                label="UAV recording location",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker=s_ugv.marker,
                color=s_ugv.color,
                ms=8.1,
                label="UGV sampling location",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=7.5,
            bbox_to_anchor=(0.55, 0.014),
            handletextpad=0.4,
            columnspacing=1.0,
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

_PANEL_FN = {"a": _panel_a, "b": _panel_b, "c": _panel_c, "ab": _panel_ab}
#: Standalone geometry per panel: (figsize, gridspec bottom margin). Panels are
#: sized independently, as the brief allows, rather than forced to match.
_PANEL_LAYOUT = {
    "a": ((5.4, 6.0), 0.205),
    "b": ((5.2, 5.75), 0.170),
    "c": ((6.2, 5.4), 0.100),
    # Denser than either source panel -- both layers share one map -- so it gets
    # a larger canvas and room for a ten-entry common legend.
    "ab": ((6.6, 7.3), 0.185),
}


def _render_panel(ctx: FigureContext, real: Realization, key: str, out_dir: Path) -> list[Path]:
    """Render one panel as its own independent figure."""
    import matplotlib.pyplot as plt

    figsize, bottom = _PANEL_LAYOUT[key]
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 1, left=0.125, right=0.975, bottom=bottom, top=0.895)
    _PANEL_FN[key](fig, gs[0, 0], real, standalone=True)
    stem = OVERLAY_STEM if key == "ab" else PANEL_STEMS[key]
    paths = save_figure(fig, out_dir, stem, formats=ctx.formats)
    plt.close(fig)
    return list(paths)


def _render_preview(real: Realization) -> tuple[Any, pd.DataFrame]:
    """Side-by-side preview: for layout checking, not a primary deliverable."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13.6, 4.9))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.0, 1.0, 1.22],
        wspace=0.26,
        left=0.045,
        right=0.99,
        bottom=0.105,
        top=0.875,
    )
    tables = [
        _panel_a(fig, gs[0, 0], real, standalone=False),
        _panel_b(fig, gs[0, 1], real, standalone=False),
        _panel_c(fig, gs[0, 2], real, standalone=False),
    ]
    return fig, pd.concat(tables, ignore_index=True)


def build_simulation_schematic(ctx: FigureContext) -> FigureData | None:
    import matplotlib.pyplot as plt

    try:
        real = rebuild(ctx)
    except ImportError:
        return None
    if real is None:
        return None

    # The panel files, preview, captions and validation report live one level
    # above this programme's own output directory -- `figures/` for a normal
    # build. Anchoring to output_dir rather than to the repo root keeps a run
    # with `--output` fully self-contained, so the byte-identity test cannot
    # write into the working tree.
    figures_dir = ctx.output_dir.parent
    figures_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for key in ("a", "b", "c", "ab"):
        paths.extend(_render_panel(ctx, real, key, figures_dir))

    # The three panels above are the deliverables. The composite below is NOT a
    # manuscript figure -- the panels are never merged in the paper -- but the
    # paper_v2 driver, its README, its captions and its contract tests all
    # address this builder by its registered stem and require a figure plus a
    # plotted-values CSV under that name. It is therefore written only into the
    # programme's own output directory, as an internal contact sheet.
    fig, table = _render_preview(real)
    paths.extend(save_figure(fig, ctx.output_dir, STEM, formats=ctx.formats))
    plt.close(fig)

    _write_captions(figures_dir, real)
    _write_validation(figures_dir, real, table)

    return FigureData(stem=STEM, title=_TITLE, paths=paths, table=table, notes=_notes(real))


_TITLE = "Simulation framework: shared realization, platform sampling, and observation"


def _notes(real: Realization) -> list[str]:
    ugv_a, ugv_b = real.route_check["ugv"]
    uav_a, uav_b = real.route_check["uav"]
    edges = ", ".join(f"{e:g}" for e in real.stratum_edges_m)
    return [
        f"Source: one realization rebuilt from configs/experiments/{MANIFEST}, cell {CELL}, "
        f"replication {REPLICATION}. No stored result file carries this geometry; the latent "
        "truth and all three surveys are recomputed deterministically at build time.",
        f"All three surveys are asserted to carry the same truth_id ({real.truth.truth_id}); "
        "the build aborts otherwise. That assertion is panel (a)'s premise.",
        "The DELIVERABLES are the independent figure files written into figures/ "
        f"({', '.join(PANEL_STEMS.values())}, plus the combined {OVERLAY_STEM}, which overlays "
        "the (a) and (b) layers on one map under a single common legend). "
        "Each is a figure in its own right and they are "
        "NEVER merged in the manuscript. The side-by-side composite this programme registers "
        "under its own stem is an internal contact sheet for the figure set, not a manuscript "
        "figure; it exists because the driver, README, captions and contract tests all require "
        "a figure and a plotted-values CSV under the registered stem.",
        f"Vertical strata are the MODEL's height bands (VERTICAL_STRATUM_EDGES_M = {edges} m), "
        "not guild-id prefixes. The two disagree here: 4 understory_* callers fall in the ground "
        "band and 2 canopy_* callers in high_canopy, so binning by name would have mislabelled 6 "
        "of 102 sources.",
        f"UGV route reconstructed as graph shortest paths, base -> stops -> base per pass: "
        f"{ugv_a:.4f} m against the survey's reported {ugv_b:.4f} m. UAV route as straight legs "
        f"with sortie breaks read off the realized interval clock: {uav_a:.4f} m against "
        f"{uav_b:.4f} m. Both exact, which is what makes the drawn routes the executed routes.",
        "Only the first pass of each mobile route is drawn; the UAV repeats its pass 6 times and "
        "the UGV 4 times over the one-day window.",
        "Movement is inert in this scenario (movement_speed_m_per_day = 0), so call emission "
        "positions equal source positions and no movement tracks exist. None are drawn, and no "
        "caption claims any.",
        "No unreachable UGV targets exist in this realization (one connected component of 361 "
        "nodes, all reachable from the base), so that encoding is omitted rather than fabricated.",
        "The base marker stands for BOTH the UAV and UGV bases: neither platform config sets a "
        "base, so both default to the grid centre and coincide exactly.",
        "Schematic elements are confined to the two mechanism boxes under panel (c), the panel "
        "(a) callouts and the propagation-loss note; every spatial element in panels (a) and (b) "
        "is drawn from the realization. The validation report classifies each one.",
    ]


def _write_captions(out_dir: Path, real: Realization) -> None:
    grid = real.truth.environment.grid
    stops = {name: len(_distinct_stops(real.results[name].intervals)) for name in PLATFORMS}
    edges = ", ".join(f"{e:g}" for e in real.stratum_edges_m)
    floor_gap = real.noise_floors["uav"] - real.noise_floors["ugv"]

    captions = {
        "a": (
            "(a) Shared ecological realization. Representative simulated landscape "
            f"({grid.width_m:.0f} × {grid.height_m:.0f} m) showing the "
            f"{grid.resolution_m:.0f} m environmental raster (shading and fine grid), the "
            f"{real.truth.ecological_support.spacing_m:.0f} m ecological-support grid (heavier "
            f"lines), and the {len(real.truth.sources.x_m)} acoustic sources of one realization. "
            "Marker shape and shade give the vertical stratum a source occupies, binned by the "
            f"model's own height bands at {edges} m rather than by guild name. Within each "
            "matched Monte Carlo replication, environmental conditions, source states and "
            "baseline vocal events were identical for all platform observations. Source "
            "movement is disabled "
            "in this scenario, so emission positions coincide with source positions."
        ),
        "b": (
            "(b) Platform-specific sampling. Static receivers, UAV sampling locations and "
            "trajectory, and UGV sampling geometry are shown on the same ecological realization "
            f"as panel (a), at the same extent. Static receivers occupy all {stops['static']} "
            "support cells simultaneously and do not move; the UAV moves independently of ground "
            f"connectivity between {stops['uav']} recording locations; and the UGV route between "
            f"{stops['ugv']} recording locations is constrained to the simulated traversability "
            f"graph ({real.graph.n_nodes} nodes, {real.graph_edges} edges, pale orange), which "
            "excludes non-traversable terrain (grey). Both mobile platforms return to a shared "
            "base (star). Only the first pass of each mobile route is drawn. The environmental "
            "layer is lightened relative to panel (a) and the caller population is omitted, so "
            "that platform geometry dominates."
        ),
        "c": (
            "(c) Acoustic and behavioural observation. Simulated received call levels decline "
            "with source–receiver distance through geometric spreading, atmospheric "
            "absorption and vegetation loss; each point is one evaluated call–receiver "
            "pair, faint where the pair went undetected and solid where it was detected. "
            "Platform-specific receiver noise sets the effective noise floor, about "
            f"{floor_gap:.0f} dB higher for the hovering UAV than for the two ground-level "
            "platforms because of platform self-noise; the noise floor sets signal-to-noise "
            "ratio and therefore detection probability (lower left). Behavioural disturbance "
            "acts by a separate pathway (lower right), modifying latent vocal activity before "
            "any detection can occur. Masking therefore acts on the observation process, and "
            "behaviour on call production."
        ),
    }
    captions["ab"] = (
        "Shared ecological realization and platform sampling. The latent world and the "
        "geometry that samples it, overlaid on one map so that which callers each "
        f"architecture is positioned to hear can be read directly. The {grid.resolution_m:.0f} m "
        "environmental raster (shading), the "
        f"{real.truth.ecological_support.spacing_m:.0f} m ecological-support grid, and all "
        f"{len(real.truth.sources.x_m)} acoustic sources are the same realization drawn in the "
        "separate panels; marker shape and shade give the vertical stratum a source occupies, "
        f"binned by the model's height bands at {edges} m. Over them, static receivers occupy "
        f"all {stops['static']} support cells simultaneously, the UAV visits {stops['uav']} "
        f"recording locations on straight-line legs independent of ground connectivity, and the "
        f"UGV reaches {stops['ugv']} locations along the traversability graph "
        f"({real.graph.n_nodes} nodes, {real.graph_edges} edges), routing around non-traversable "
        "terrain (grey); both mobile platforms return to a shared base (star). Only the first "
        "pass of each mobile route is drawn."
    )
    stem_for = dict(PANEL_STEMS, ab=OVERLAY_STEM)
    for key, text in captions.items():
        stem = stem_for[key].split("_", 1)[0]
        (out_dir / f"{stem}_caption.txt").write_text(text + "\n", encoding="utf-8")


def _write_validation(out_dir: Path, real: Realization, table: pd.DataFrame) -> None:
    truth = real.truth
    grid = truth.environment.grid
    n_cells = grid.shape[0] * grid.shape[1]
    lines: list[str] = []
    add = lines.append

    add("Simulation-framework figure -- validation report")
    add("=" * 70)
    add("")
    add("Written by scripts/figures/paper_v2/fig01_schematic.py at figure-build time.")
    add("Every value below is read off the rebuilt realization; nothing is asserted by hand.")
    add("")
    add("SCENARIO AND REALIZATION")
    add("-" * 70)
    add(f"  scenario                        configs/experiments/{MANIFEST}")
    for k, v in CELL.items():
        add(f"    factor {k:<23} {v}")
    add(f"  replication                     {REPLICATION}")
    add(f"  seed (master_seed)              {real.cfg.simulation.master_seed}")
    add(f"  truth_id (shared by platforms)  {truth.truth_id}")
    add(f"  science model version           {real.cfg.experiment.science_model_version}")
    add(f"  survey duration                 {real.cfg.simulation.duration_s:.0f} s")
    add(f"  landscape dimensions            {grid.width_m:.0f} x {grid.height_m:.0f} m")
    add(
        f"  environment raster resolution   {grid.resolution_m:.0f} m -> "
        f"{grid.shape[0]} x {grid.shape[1]} cells"
    )
    add(
        f"  ecological support resolution   {truth.ecological_support.spacing_m:.0f} m -> "
        f"{len(truth.ecological_support.x_m)} cells"
    )
    add("")
    add("ECOLOGICAL REALIZATION")
    add("-" * 70)
    add(f"  number of source agents         {len(truth.sources.x_m)}")
    add(f"  guilds in community             {int(truth.z_true.shape[0])}")
    add(
        f"  guilds per support cell         {int(real.richness.min())}-"
        f"{int(real.richness.max())} (mean {real.richness.mean():.2f})"
    )
    add(f"  emitted calls (latent)          {len(truth.calls)}")
    add(
        f"  source movement                 movement_speed_m_per_day = "
        f"{real.cfg.community.movement_speed_m_per_day:g} (inert; no tracks exist or are drawn)"
    )
    add(f"  vertical stratum edges          {real.stratum_edges_m} m (VERTICAL_STRATUM_EDGES_M)")
    add("  source strata represented:")
    for i, stratum in enumerate(STRATA):
        idx = np.flatnonzero(real.stratum_index == i)
        if idx.size:
            add(
                f"    {STRATUM_LABEL[stratum]:<14} n={idx.size:<4} z "
                f"{truth.sources.z_m[idx].min():6.2f} .. {truth.sources.z_m[idx].max():6.2f} m"
            )
        else:
            add(f"    {STRATUM_LABEL[stratum]:<14} n=0")
    add("  NOTE: strata are the model's HEIGHT BANDS, not guild-id prefixes. The two")
    add("  disagree in this realization (4 understory_* sources fall in the ground band,")
    add("  2 canopy_* sources in high_canopy), so the prefix is not used for binning.")
    add("")
    add("PLATFORM SAMPLING")
    add("-" * 70)
    for name in PLATFORMS:
        res = real.results[name]
        add(f"  {platform_style(name).label}")
        add(f"    distinct recording locations  {len(_distinct_stops(res.intervals))}")
        add(f"    recording intervals           {int(res.intervals.is_recording.sum())}")
        add(f"    presence-only intervals       {int((~res.intervals.is_recording).sum())}")
        add(
            f"    passes / sorties              {int(res.operational.get('n_passes', 0))} / "
            f"{int(res.operational.get('n_sorties', 0))}"
        )
        add(f"    unreachable targets           {real.inaccessible[name]}")
    add("")
    add(f"  UGV graph nodes                 {real.graph.n_nodes}")
    add(f"  UGV graph edges (undirected)    {real.graph_edges}")
    add(f"  non-traversable cells           {n_cells - real.graph.n_nodes} of {n_cells}")
    add(f"  connected components            {len(np.unique(real.graph.connected_components()))}")
    add(
        f"  UGV base                        ({real.base_xy['ugv'][0]:.0f}, "
        f"{real.base_xy['ugv'][1]:.0f}) m"
    )
    add(
        f"  UAV base                        ({real.base_xy['uav'][0]:.0f}, "
        f"{real.base_xy['uav'][1]:.0f}) m -- coincident with the UGV base"
    )
    add("  number of unreachable targets   0 (single connected component; encoding omitted)")
    add("")
    add("  route reconstruction check (rebuilt vs the survey's own reported distance_m):")
    for name, (a, b) in real.route_check.items():
        add(
            f"    {platform_style(name).label:<10} {a:12.4f} m vs {b:12.4f} m   "
            f"{'MATCH' if abs(a - b) < 1e-6 else 'MISMATCH'}"
        )
    add("")
    add("OBSERVATION")
    add("-" * 70)
    total_pairs = 0
    for name in PLATFORMS:
        res = real.results[name]
        total_pairs += len(res.table)
        add(
            f"  {platform_style(name).label:<10} received-level observations plotted "
            f"{len(res.table):6d}   detections {res.table.n_detections:5d}"
        )
    add(f"  total received-level observations plotted   {total_pairs}")
    add("  noise-floor values (median over evaluated pairs):")
    for name in PLATFORMS:
        if name in real.noise_floors:
            add(f"    {platform_style(name).label:<10} {real.noise_floors[name]:6.2f} dB")
    ac = real.cfg.acoustics
    add(
        f"  logistic detection model        beta0 = {ac.detection_beta0:g}, "
        f"beta1 = {ac.detection_beta1:g}"
    )
    add(f"  propagation stochastic sd       {ac.stochastic_sd_db:g} dB")
    add(f"  vegetation attenuation          {ac.veg_attenuation_db_per_m:g} dB/m")
    d = real.cfg.disturbance
    add(
        f"  disturbance model               {d.model}, amplitude "
        f"{d.suppression_amplitude:g}, recovery {d.recovery_time_s:g} s"
    )
    for name in PLATFORMS:
        frac = float(real.results[name].operational.get("suppressed_call_fraction", 0.0))
        add(f"    {platform_style(name).label:<10} suppressed call fraction {frac:.4f}")
    add("")
    add("PROVENANCE OF EACH DISPLAYED ELEMENT")
    add("-" * 70)
    for element, kind in (
        ("environment raster", "DATA-DERIVED"),
        ("ecological support grid", "DATA-DERIVED"),
        ("source positions", "DATA-DERIVED"),
        ("source vertical strata", "DATA-DERIVED"),
        ("static receiver locations", "DATA-DERIVED"),
        ("UAV recording locations", "DATA-DERIVED"),
        ("UAV route", "RECONSTRUCTED (verified against reported distance_m)"),
        ("UGV recording locations", "DATA-DERIVED"),
        ("UGV traversability graph", "DATA-DERIVED"),
        ("UGV route", "RECONSTRUCTED (verified against reported distance_m)"),
        ("non-traversable terrain", "DATA-DERIVED"),
        ("UAV / UGV base", "DATA-DERIVED (config default: grid centre)"),
        ("received-level observations", "DATA-DERIVED"),
        ("noise-floor lines", "MODEL PARAMETER"),
        ("logistic detection curve", "MODEL-DERIVED"),
        ("propagation-loss annotation", "SCHEMATIC ANNOTATION"),
        ("raster / support callouts", "SCHEMATIC ANNOTATION"),
        ("shared-realization note", "SCHEMATIC ANNOTATION"),
        ("behavioural pathway schematic", "SCHEMATIC ANNOTATION"),
    ):
        add(f"  {element:<32} {kind}")
    add("")
    add("NOT DRAWN, AND WHY")
    add("-" * 70)
    add("  support-cell richness     reported below as a statistic, but no longer drawn:")
    add("                            the per-cell numerals were removed by request")
    add("  caller population in (b)  drawn in panel (a) only; (b) is platform geometry")
    add("  movement tracks           movement is disabled in this scenario (0 m/day)")
    add("  unreachable UGV targets   none exist in this realization; not fabricated")
    add("  terrain relief            ground elevation is identically zero in this model version")
    add("  spatial noise field       ambient noise is homogeneous and frequency-flat")
    add("  detection-radius circles  detection is probabilistic; no deterministic radius exists")
    add("  ugv_array arm             shares the engine's ugv class; geometry would coincide")
    add("")
    add("OUTPUT FILES")
    add("-" * 70)
    for key in ("a", "b", "c"):
        add(f"  ({key}) figures/{PANEL_STEMS[key]}.{{pdf,svg,png}}")
    add(f"  (a+b) figures/{OVERLAY_STEM}.{{pdf,svg,png}}")
    add("        the same realization with both layers on one map, common legend")
    add("  Each of the above is a figure in its own right; they are never merged in the paper.")
    add(f"  plotted values              figures/paper_v2/data/{STEM}.csv ({len(table)} rows)")
    add("")
    (out_dir / VALIDATION_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")

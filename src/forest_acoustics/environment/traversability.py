"""UGV traversability field and weighted routing graph (math-model doc SS4.4, SS12.2).

This module implements two related but distinct things:

1. A per-cell **traversability score** ``tau`` in ``[0, 1]`` (SS4.4) that
   determines whether a cell is passable at all, via a sigmoid of a linear
   combination of penalty terms (slope, terrain roughness, vegetation
   obstruction, explicit obstacles).
2. A **weighted 8-connected grid graph** over the passable cells (SS12.2)
   used for UGV routing, with Dijkstra-based shortest-path queries,
   reachability, and connected-component labeling. No ``scipy`` dependency:
   graph algorithms are implemented directly with ``numpy`` and ``heapq``.

Every penalty/cost term is documented at its point of computation so that
the "transparent assumptions" requirement (CLAUDE.md, "Design principles")
is satisfied: nothing here is a hidden correction factor.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "TraversabilityGraph",
    "build_traversability_graph",
    "passable_mask",
    "traversability_field",
]

#: Default deterministic RNG seed used to draw the synthetic obstacle mask
#: when `traversability_field`/`build_traversability_graph` are called
#: without an injected generator. Kept as an explicit module constant (never
#: a bare literal at the call site) so the fallback is documented and greppable.
_DEFAULT_OBSTACLE_SEED = 0

#: Maximum Chebyshev-distance search radius, in grid cells, that
#: `TraversabilityGraph.world_to_node` will expand outward through while
#: looking for the nearest passable cell to an impassable query point. Cells
#: beyond this radius are treated as "no passable cell nearby" (returns
#: `None`) rather than searching the entire map, which keeps the snap lookup
#: cheap and bounded.
_SNAP_MAX_RADIUS_CELLS = 5


# ---------------------------------------------------------------------------
# Per-cell penalty terms (SS4.4)
# ---------------------------------------------------------------------------


def _slope_penalty(
    ground_elevation_m: NDArray[np.float64], resolution_m: float
) -> NDArray[np.float64]:
    """Per-cell slope penalty, in ``[0, 1]``, from the terrain gradient.

    Computed as the magnitude of the (row-major, y-first) terrain gradient
    ``sqrt((d elev / dy)**2 + (d elev / dx)**2)`` via `numpy.gradient` with
    cell spacing `resolution_m` (central differences interior, one-sided at
    the edges). This magnitude is a dimensionless "rise over run" slope
    (0 = flat, 1 = a 45-degree/100%% grade). It is clipped to ``[0, 1]`` so a
    slope at or beyond 45 degrees saturates the penalty rather than growing
    without bound; flat terrain gives exactly 0 everywhere.

    `numpy.gradient` requires at least 2 cells along an axis to estimate a
    derivative; a degenerate grid with a single row or single column (e.g.
    a 1-cell-wide test corridor) has no spatial variation to measure along
    that axis, so its contribution is treated as exactly 0 rather than
    raising.
    """
    ny, nx = ground_elevation_m.shape
    grad_y = (
        np.gradient(ground_elevation_m, resolution_m, axis=0)
        if ny > 1
        else np.zeros_like(ground_elevation_m)
    )
    grad_x = (
        np.gradient(ground_elevation_m, resolution_m, axis=1)
        if nx > 1
        else np.zeros_like(ground_elevation_m)
    )
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    return np.clip(magnitude, 0.0, 1.0)


def _local_variation(field_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean absolute difference between each cell and its 8 neighbors.

    Boundary cells are edge-padded (replicate the boundary value), so a
    missing neighbor outside the grid contributes zero difference rather
    than an artificial edge effect. Used as the raw (un-normalized) local
    roughness proxy for `_roughness_penalty` below.
    """
    ny, nx = field_values.shape
    padded = np.pad(field_values, 1, mode="edge")
    total = np.zeros_like(field_values)
    count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
            total += np.abs(shifted - field_values)
            count += 1
    return total / count


def _roughness_penalty(canopy_height_m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Per-cell terrain-roughness penalty, in ``[0, 1]``.

    Uses local (8-neighbor) variation of `canopy_height_m` as a roughness
    proxy (documented MVP assumption: canopy-height variability stands in
    for understory/ground clutter, since a dedicated ground-roughness raster
    is not part of the Milestone-2 environment). The raw mean-absolute-
    neighbor-difference field is normalized by its own maximum so the result
    is always in ``[0, 1]``; this is a data-relative (min-max against this
    scenario's roughest cell) normalization, not an absolute physical scale,
    and is documented here rather than hidden. A homogeneous canopy (uniform
    height) gives exactly 0 everywhere.
    """
    raw = _local_variation(canopy_height_m)
    peak = raw.max()
    if peak > 0:
        return raw / peak
    return np.zeros_like(raw)


def _neighbor_obstacle_fraction(obstacle_mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Fraction of each cell's 8 neighbors that are explicit obstacles.

    Out-of-bounds neighbors (at the grid edge) are treated as *not*
    obstacles (zero-padded) so edge cells are not penalized merely for
    being near the boundary of the surveyed rectangle. Used for the
    `edge_obstacle_weight` term of the graph edge cost (SS12.2, eq92).
    """
    ny, nx = obstacle_mask.shape
    padded = np.pad(obstacle_mask.astype(np.float64), 1, mode="constant", constant_values=0.0)
    total = np.zeros((ny, nx), dtype=np.float64)
    count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = padded[1 + dy : 1 + dy + ny, 1 + dx : 1 + dx + nx]
            total += shifted
            count += 1
    return total / count


def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable logistic sigmoid, elementwise."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-np.clip(x, -700.0, 700.0))),
        np.exp(np.clip(x, -700.0, 700.0)) / (1.0 + np.exp(np.clip(x, -700.0, 700.0))),
    )


def _draw_obstacle_mask(
    shape: tuple[int, int], obstacle_density: float, gen: np.random.Generator | None
) -> NDArray[np.bool_]:
    """Draw a boolean obstacle mask with exactly ``round(density * n_cells)`` obstacles.

    Obstacle cells are chosen uniformly at random without replacement from
    all grid cells. When `gen` is `None`, a fresh, module-documented default
    generator (`numpy.random.default_rng(_DEFAULT_OBSTACLE_SEED)`, seed 0)
    is used instead, so a caller that does not care about obstacle-draw
    reproducibility across independent runs still gets a deterministic
    field rather than one seeded from OS entropy.
    """
    ny, nx = shape
    n_cells = ny * nx
    n_obstacles = int(round(obstacle_density * n_cells))
    rng = gen if gen is not None else np.random.default_rng(_DEFAULT_OBSTACLE_SEED)
    mask_flat = np.zeros(n_cells, dtype=bool)
    if n_obstacles > 0:
        chosen = rng.choice(n_cells, size=n_obstacles, replace=False)
        mask_flat[chosen] = True
    return mask_flat.reshape(shape)


def traversability_field(
    env: object, cfg: object, gen: np.random.Generator | None = None
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Compute the per-cell traversability score `tau` and obstacle mask.

    ``tau = sigmoid(intercept - slope_coef * slope_penalty
                             - roughness_coef * roughness_penalty
                             - vegetation_coef * vegetation_penalty
                             - obstacle_coef * obstacle_mask)``

    Penalty terms (each documented at its own function):

    - ``slope_penalty``: clipped gradient magnitude of
      `env.ground_elevation_m` (see `_slope_penalty`); 0 on flat terrain.
    - ``roughness_penalty``: normalized local variation of
      `env.canopy_height_m` (see `_roughness_penalty`); 0 on a homogeneous
      canopy.
    - ``vegetation_penalty``: `env.canopy_cover` directly (already in
      ``[0, 1]``); no further transform.
    - ``obstacle_mask``: a random boolean field with exactly
      ``round(cfg.obstacle_density * n_cells)`` obstacle cells (see
      `_draw_obstacle_mask`); drawn from `gen` if provided, else a
      deterministic default generator seeded with `_DEFAULT_OBSTACLE_SEED`.

    Args:
        env: an `forest_acoustics.environment.Environment`-like object
            exposing `.grid` (with `.shape` and `.resolution_m`),
            `.ground_elevation_m`, `.canopy_height_m`, and `.canopy_cover`.
        cfg: a `forest_acoustics.config.TraversabilityCfg`-like object.
        gen: injected random generator for the obstacle draw; see above.

    Returns:
        ``(tau, obstacle_mask)``, both of shape `env.grid.shape`; `tau` is a
        `float64` array in ``[0, 1]``, `obstacle_mask` is a `bool` array.
    """
    grid = env.grid  # type: ignore[attr-defined]
    shape = grid.shape

    slope_penalty = _slope_penalty(env.ground_elevation_m, grid.resolution_m)  # type: ignore[attr-defined]
    roughness_penalty = _roughness_penalty(env.canopy_height_m)  # type: ignore[attr-defined]
    vegetation_penalty = env.canopy_cover  # type: ignore[attr-defined]
    obstacle_mask = _draw_obstacle_mask(shape, cfg.obstacle_density, gen)  # type: ignore[attr-defined]

    logit = (
        cfg.intercept  # type: ignore[attr-defined]
        - cfg.slope_coef * slope_penalty  # type: ignore[attr-defined]
        - cfg.roughness_coef * roughness_penalty  # type: ignore[attr-defined]
        - cfg.vegetation_coef * vegetation_penalty  # type: ignore[attr-defined]
        - cfg.obstacle_coef * obstacle_mask.astype(np.float64)  # type: ignore[attr-defined]
    )
    tau = _sigmoid(logit)
    return tau, obstacle_mask


def passable_mask(
    tau: NDArray[np.float64], obstacle_mask: NDArray[np.bool_], cfg: object
) -> NDArray[np.bool_]:
    """A cell is passable when ``tau >= cfg.passable_threshold`` and it is not an obstacle."""
    return (tau >= cfg.passable_threshold) & ~obstacle_mask  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Weighted routing graph (SS12.2)
# ---------------------------------------------------------------------------

#: 8-connectivity neighbor offsets used once per node (the other 4 are
#: covered from the neighbor's own perspective) to build each undirected
#: edge exactly once: east, south, south-east, south-west.
_FORWARD_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass
class TraversabilityGraph:
    """A weighted, undirected, 8-connected grid graph over passable cells only.

    Nodes are the cells where `passable_mask` is `True`; impassable cells
    (low `tau` or explicit obstacle) never become nodes and never appear in
    any edge. Node ids are assigned in row-major (`iy` outer, `ix` inner)
    order over the passable cells.

    Edge cost between adjacent passable cells ``u``, ``v`` (SS12.2, eq92)::

        cost(u, v) = edge_distance_weight * step_dist_m
                   + edge_slope_weight * |elev_v - elev_u|
                   + edge_roughness_weight * roughness_avg
                   + edge_obstacle_weight * obstacle_proximity

    where:

    - ``step_dist_m`` is the Euclidean cell-center distance: `resolution_m`
      for an orthogonal step, ``sqrt(2) * resolution_m`` for a diagonal one.
    - ``elev_u``/``elev_v`` are `ground_elevation_m` at the two cells, so
      this term is the raw (meters) elevation difference along the edge --
      distinct from the sigmoid's `slope_penalty`, which is a normalized,
      whole-field quantity used only for the passability decision.
    - ``roughness_avg`` is the average of the two cells' `roughness_penalty`
      (the same normalized ``[0, 1]`` per-cell value computed for `tau`;
      reused here rather than recomputed).
    - ``obstacle_proximity`` is the average of the two cells' fraction of
      8-neighbors that are explicit obstacles (see
      `_neighbor_obstacle_fraction`); an edge that hugs an obstacle boundary
      costs more even though it never touches an obstacle cell directly.

    All four weights are validated non-negative by `TraversabilityCfg`, and
    every input term is non-negative by construction, so `cost(u, v)` is
    always >= 0 as Dijkstra requires.

    Construct via `build_traversability_graph`, not directly.
    """

    grid: object
    passable: NDArray[np.bool_]
    node_id_grid: NDArray[np.int64]
    node_iy: NDArray[np.intp]
    node_ix: NDArray[np.intp]
    adjacency: list[list[tuple[int, float]]]
    n_nodes: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_nodes = int(self.node_iy.shape[0])

    # -- node lookup ---------------------------------------------------

    def node_index(self, iy: int, ix: int) -> int | None:
        """Graph node id for grid cell ``(iy, ix)``, or `None` if impassable."""
        node_id = int(self.node_id_grid[iy, ix])
        return node_id if node_id >= 0 else None

    def node_xy(self, node: int) -> tuple[float, float]:
        """Cell-center world coordinates ``(x_m, y_m)`` of `node`."""
        self._check_node(node)
        iy = int(self.node_iy[node])
        ix = int(self.node_ix[node])
        return self.grid.index_to_world(ix, iy)  # type: ignore[attr-defined]

    def world_to_node(self, x_m: float, y_m: float) -> int | None:
        """Node id for the cell containing ``(x_m, y_m)``.

        If that cell is passable, its node id is returned directly. If it is
        impassable (or out of bounds, since `Grid.world_to_index` clips to
        the nearest cell), this snaps to the nearest passable cell by
        expanding a Chebyshev-distance search ring by ring (radius
        1, 2, ..., up to `_SNAP_MAX_RADIUS_CELLS`); among passable candidates
        found at the first radius that yields any, the one with the
        smallest Euclidean distance to the query cell wins, with ties
        broken by row-major (`iy`, then `ix`) order for determinism. If no
        passable cell is found within that radius, `None` is returned.
        """
        ix0, iy0 = self.grid.world_to_index(x_m, y_m)  # type: ignore[attr-defined]
        direct = self.node_index(iy0, ix0)
        if direct is not None:
            return direct

        ny, nx = self.passable.shape
        for radius in range(1, _SNAP_MAX_RADIUS_CELLS + 1):
            best_node: int | None = None
            best_dist2 = np.inf
            best_key: tuple[int, int] | None = None
            iy_lo, iy_hi = max(0, iy0 - radius), min(ny - 1, iy0 + radius)
            ix_lo, ix_hi = max(0, ix0 - radius), min(nx - 1, ix0 + radius)
            for iy in range(iy_lo, iy_hi + 1):
                for ix in range(ix_lo, ix_hi + 1):
                    # Only consider the *ring* boundary at this radius; interior
                    # cells were already checked (and rejected) at a smaller radius.
                    if max(abs(iy - iy0), abs(ix - ix0)) != radius:
                        continue
                    if not self.passable[iy, ix]:
                        continue
                    dist2 = float((iy - iy0) ** 2 + (ix - ix0) ** 2)
                    key = (iy, ix)
                    if dist2 < best_dist2 or (
                        dist2 == best_dist2 and (best_key is None or key < best_key)
                    ):
                        best_dist2 = dist2
                        best_key = key
                        best_node = self.node_index(iy, ix)
            if best_node is not None:
                return best_node
        return None

    def _check_node(self, node: int) -> None:
        if not (0 <= node < self.n_nodes):
            raise ValueError(f"node id {node} out of range [0, {self.n_nodes})")

    # -- shortest paths --------------------------------------------------

    def _dijkstra(self, src: int) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        dist = np.full(self.n_nodes, np.inf, dtype=np.float64)
        prev = np.full(self.n_nodes, -1, dtype=np.int64)
        if self.n_nodes == 0:
            return dist, prev
        dist[src] = 0.0
        visited = np.zeros(self.n_nodes, dtype=bool)
        heap: list[tuple[float, int]] = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if visited[u]:
                continue
            visited[u] = True
            for v, w in self.adjacency[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        return dist, prev

    def single_source_costs(self, src_node: int) -> NDArray[np.float64]:
        """Dijkstra cost from `src_node` to every node (`inf` where unreachable)."""
        self._check_node(src_node)
        dist, _prev = self._dijkstra(src_node)
        return dist

    def shortest_path_cost(self, src_node: int, dst_node: int) -> float:
        """Composite edge-cost distance from `src_node` to `dst_node` (`inf` if unreachable)."""
        self._check_node(dst_node)
        return float(self.single_source_costs(src_node)[dst_node])

    def shortest_path(self, src_node: int, dst_node: int) -> list[int]:
        """Node sequence of the cost-shortest path (empty list if unreachable)."""
        self._check_node(src_node)
        self._check_node(dst_node)
        if src_node == dst_node:
            return [src_node]
        _dist, prev = self._dijkstra(src_node)
        if prev[dst_node] < 0:
            return []
        path = [dst_node]
        node = dst_node
        while node != src_node:
            node = int(prev[node])
            path.append(node)
        path.reverse()
        return path

    def path_length_m(self, src_node: int, dst_node: int) -> float:
        """Geometric length (sum of Euclidean step lengths) of the cost-shortest path, in meters.

        Distinct from `shortest_path_cost`, which is the composite routing
        cost (including slope/roughness/obstacle penalties), not a physical
        distance. `inf` if unreachable.
        """
        path = self.shortest_path(src_node, dst_node)
        if not path:
            return float(np.inf)
        total = 0.0
        for a, b in zip(path[:-1], path[1:], strict=True):
            xa, ya = self.node_xy(a)
            xb, yb = self.node_xy(b)
            total += float(np.hypot(xb - xa, yb - ya))
        return total

    def is_reachable(self, src_node: int, dst_node: int) -> bool:
        """Whether `dst_node` is reachable from `src_node`."""
        return np.isfinite(self.shortest_path_cost(src_node, dst_node))

    def reachable_mask(self, src_node: int) -> NDArray[np.bool_]:
        """Boolean mask (length `n_nodes`) of nodes reachable from `src_node`."""
        return np.isfinite(self.single_source_costs(src_node))

    def connected_components(self) -> NDArray[np.int64]:
        """Integer connected-component label per node (BFS over the undirected graph)."""
        labels = np.full(self.n_nodes, -1, dtype=np.int64)
        next_label = 0
        for start in range(self.n_nodes):
            if labels[start] >= 0:
                continue
            labels[start] = next_label
            queue = [start]
            head = 0
            while head < len(queue):
                u = queue[head]
                head += 1
                for v, _w in self.adjacency[u]:
                    if labels[v] < 0:
                        labels[v] = next_label
                        queue.append(v)
            next_label += 1
        return labels


def build_traversability_graph(
    env: object, cfg: object, gen: np.random.Generator | None = None
) -> TraversabilityGraph:
    """Compute the traversability field, passable mask, and weighted routing graph.

    See `traversability_field` for the field/obstacle-mask derivation and
    `TraversabilityGraph` for the edge-cost formula (SS12.2, eq92).
    """
    grid = env.grid  # type: ignore[attr-defined]
    resolution_m = grid.resolution_m
    tau, obstacle_mask = traversability_field(env, cfg, gen)
    passable = passable_mask(tau, obstacle_mask, cfg)

    roughness_penalty = _roughness_penalty(env.canopy_height_m)  # type: ignore[attr-defined]
    obstacle_proximity = _neighbor_obstacle_fraction(obstacle_mask)
    ground_elevation_m = env.ground_elevation_m  # type: ignore[attr-defined]

    ny, nx = passable.shape
    node_id_grid = np.full((ny, nx), -1, dtype=np.int64)
    node_iy, node_ix = np.nonzero(passable)
    node_id_grid[node_iy, node_ix] = np.arange(node_iy.shape[0], dtype=np.int64)
    n_nodes = int(node_iy.shape[0])

    edge_distance_weight = cfg.edge_distance_weight  # type: ignore[attr-defined]
    edge_slope_weight = cfg.edge_slope_weight  # type: ignore[attr-defined]
    edge_roughness_weight = cfg.edge_roughness_weight  # type: ignore[attr-defined]
    edge_obstacle_weight = cfg.edge_obstacle_weight  # type: ignore[attr-defined]

    adjacency: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for iy, ix in zip(node_iy.tolist(), node_ix.tolist(), strict=True):
        u = int(node_id_grid[iy, ix])
        for dy, dx in _FORWARD_NEIGHBOR_OFFSETS:
            jy, jx = iy + dy, ix + dx
            if not (0 <= jy < ny and 0 <= jx < nx):
                continue
            if not passable[jy, jx]:
                continue
            v = int(node_id_grid[jy, jx])
            step_dist_m = resolution_m if (dy == 0 or dx == 0) else resolution_m * np.sqrt(2.0)
            slope_term = abs(float(ground_elevation_m[jy, jx]) - float(ground_elevation_m[iy, ix]))
            roughness_avg = 0.5 * (
                float(roughness_penalty[iy, ix]) + float(roughness_penalty[jy, jx])
            )
            obstacle_avg = 0.5 * (
                float(obstacle_proximity[iy, ix]) + float(obstacle_proximity[jy, jx])
            )
            cost = (
                edge_distance_weight * step_dist_m
                + edge_slope_weight * slope_term
                + edge_roughness_weight * roughness_avg
                + edge_obstacle_weight * obstacle_avg
            )
            adjacency[u].append((v, cost))
            adjacency[v].append((u, cost))

    return TraversabilityGraph(
        grid=grid,
        passable=passable,
        node_id_grid=node_id_grid,
        node_iy=node_iy,
        node_ix=node_ix,
        adjacency=adjacency,
    )

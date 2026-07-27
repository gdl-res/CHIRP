"""Static acoustic-station platform: placement, schedule, and network bundle.

Implements the Milestone-2 reference platform: fixed-location, non-moving
recording stations. See ``CLAUDE.md`` ("Static stations") for the scientific
requirements this module targets:

- four placement policies (random, grid, habitat-stratified, maximin);
- continuous or scheduled recording, expressed as a
  :class:`~forest_acoustics.platforms.base.RecordingSchedule`;
- a one-time deployment-disturbance *amplitude*
  (``deploy_disturbance_db``) -- the behavioral *effect* of this amplitude is
  implemented by the Milestone-6 disturbance module, not here;
- full-reference vs. budget-matched networks, expressed simply as two
  :class:`~forest_acoustics.config.models.StaticStationCfg` instances that
  differ in ``n_stations`` (see
  :func:`forest_acoustics.platforms.energy.match_budget_n_stations` for
  deriving a matched count).

Static stations never move: :class:`StaticNetwork` carries no motion, route,
or per-timestep position update. Recurrent platform self-noise while
recording is a :mod:`forest_acoustics.sensors.platform_noise` concern, not
this module's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.simulation.records import StationLayout

from .base import RecordingSchedule

if TYPE_CHECKING:
    from forest_acoustics.config.models import SensorCfg, StaticStationCfg
    from forest_acoustics.environment import Environment
    from forest_acoustics.simulation.seeds import SeedManager

__all__ = ["StaticNetwork", "build_schedule", "place_stations"]


def _grid_positions(n: int, width_m: float, height_m: float) -> np.ndarray:
    """A near-square lattice of ``n`` interior points spanning the extent.

    Cell-center-style spacing (``(i + 0.5) / ncols``) keeps every point
    strictly interior to ``(0, width_m) x (0, height_m)``, avoiding the
    boundary edges as required.
    """
    aspect = width_m / height_m
    ncols = max(1, int(round(np.sqrt(n * aspect))))
    nrows = int(np.ceil(n / ncols))
    ncols = int(np.ceil(n / nrows))

    xs = (np.arange(ncols) + 0.5) / ncols * width_m
    ys = (np.arange(nrows) + 0.5) / nrows * height_m
    xx, yy = np.meshgrid(xs, ys)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return points[:n]


def _random_positions(
    n: int, width_m: float, height_m: float, gen: np.random.Generator
) -> np.ndarray:
    """``n`` points drawn uniformly at random within ``[0, width_m) x [0, height_m)``."""
    x = gen.uniform(0.0, width_m, size=n)
    y = gen.uniform(0.0, height_m, size=n)
    return np.stack([x, y], axis=1)


def _apportion_by_area(n_stations: int, class_areas: dict[int, int]) -> dict[int, int]:
    """Largest-remainder apportionment of ``n_stations`` across habitat classes.

    Allocation is proportional to each class's cell count (``class_areas``).
    Classes with nonzero area are additionally guaranteed at least one
    station whenever ``n_stations >= len(class_areas)`` (stealing one station
    from the currently-largest allocation if needed), so that a
    multi-habitat landscape is not accidentally reduced to a single
    represented class by rounding alone. This is a documented MVP
    simplification; richer stratified-allocation rules may be added later.
    """
    classes = list(class_areas.keys())
    total_area = sum(class_areas.values())
    if n_stations <= 0 or total_area <= 0:
        return dict.fromkeys(classes, 0)

    raw = {c: n_stations * class_areas[c] / total_area for c in classes}
    alloc = {c: int(np.floor(raw[c])) for c in classes}
    remainder = n_stations - sum(alloc.values())

    order = sorted(classes, key=lambda c: raw[c] - alloc[c], reverse=True)
    for c in order[:remainder]:
        alloc[c] += 1

    if n_stations >= len(classes):
        for c in classes:
            if alloc[c] == 0 and class_areas[c] > 0:
                donor = max(alloc, key=lambda k: alloc[k])
                if alloc[donor] > 1:
                    alloc[donor] -= 1
                    alloc[c] += 1

    return alloc


def _random_point_in_class(
    env: Environment, class_id: int, gen: np.random.Generator
) -> tuple[float, float]:
    """A random point within a randomly chosen cell of ``class_id``, jittered within the cell."""
    rows, cols = np.nonzero(env.habitat_class == class_id)
    idx = int(gen.integers(0, len(rows)))
    iy, ix = int(rows[idx]), int(cols[idx])
    cx, cy = env.grid.index_to_world(ix, iy)
    half = env.grid.resolution_m / 2.0
    x = float(np.clip(cx + gen.uniform(-half, half), 0.0, env.grid.width_m - 1e-9))
    y = float(np.clip(cy + gen.uniform(-half, half), 0.0, env.grid.height_m - 1e-9))
    return x, y


def _habitat_stratified_positions(n: int, env: Environment, gen: np.random.Generator) -> np.ndarray:
    """Stations allocated across habitat classes proportional to class area."""
    classes, counts = np.unique(env.habitat_class, return_counts=True)
    class_areas = {int(c): int(cnt) for c, cnt in zip(classes, counts, strict=True)}
    alloc = _apportion_by_area(n, class_areas)

    points: list[tuple[float, float]] = []
    for class_id, count in alloc.items():
        for _ in range(count):
            points.append(_random_point_in_class(env, class_id, gen))
    # Rounding can occasionally under-allocate by construction only if every
    # class has zero area, which _apportion_by_area already guards against;
    # this assertion documents that invariant rather than silently truncating.
    assert len(points) == n, f"stratified allocation produced {len(points)} points, expected {n}"
    return np.asarray(points, dtype=np.float64)


def _maximin_positions(
    n: int, width_m: float, height_m: float, gen: np.random.Generator
) -> np.ndarray:
    """Greedy farthest-point sampling: start random, then maximize min distance.

    Candidates are drawn from a finite random pool (rather than solving a
    continuous max-min optimization) as a documented MVP simplification --
    good enough spatial spread for a few dozen stations without an external
    optimization dependency.
    """
    n_candidates = max(200, 20 * n)
    candidates = np.stack(
        [gen.uniform(0.0, width_m, n_candidates), gen.uniform(0.0, height_m, n_candidates)],
        axis=1,
    )
    remaining_mask = np.ones(n_candidates, dtype=bool)

    first = int(gen.integers(0, n_candidates))
    chosen = candidates[first : first + 1].copy()
    remaining_mask[first] = False

    for _ in range(1, n):
        remaining_indices = np.nonzero(remaining_mask)[0]
        if len(remaining_indices) == 0:
            break
        remaining = candidates[remaining_indices]
        dists = np.min(
            np.linalg.norm(remaining[:, np.newaxis, :] - chosen[np.newaxis, :, :], axis=2),
            axis=1,
        )
        best_local = int(np.argmax(dists))
        best_global = int(remaining_indices[best_local])
        chosen = np.vstack([chosen, candidates[best_global : best_global + 1]])
        remaining_mask[best_global] = False

    return chosen


def place_stations(
    cfg: StaticStationCfg, env: Environment, gen: np.random.Generator
) -> StationLayout:
    """Place ``cfg.n_stations`` static-station sites over ``env``'s grid extent.

    Dispatches on ``cfg.placement`` ("random", "grid", "habitat_stratified",
    "maximin"; see the corresponding private helpers). Sensor height is
    ``ground_elevation_m_at(x, y) + cfg.sensor.mounting_height_m`` and the
    per-site habitat covariate is ``env.canopy_cover_at(x, y)``, matching the
    occupancy-model covariate used elsewhere in the pipeline.
    """
    n = cfg.n_stations
    width_m = env.grid.width_m
    height_m = env.grid.height_m

    if cfg.placement == "grid":
        xy = _grid_positions(n, width_m, height_m)
    elif cfg.placement == "random":
        xy = _random_positions(n, width_m, height_m, gen)
    elif cfg.placement == "habitat_stratified":
        xy = _habitat_stratified_positions(n, env, gen)
    elif cfg.placement == "maximin":
        xy = _maximin_positions(n, width_m, height_m, gen)
    else:  # pragma: no cover -- unreachable given the pydantic Literal constraint
        raise ValueError(f"Unknown placement policy: {cfg.placement!r}")

    x_m = xy[:, 0]
    y_m = xy[:, 1]
    z_m = env.ground_elevation_m_at(x_m, y_m) + cfg.sensor.mounting_height_m
    habitat_covariate = env.canopy_cover_at(x_m, y_m)

    return StationLayout(
        site_id=np.arange(n, dtype=np.int64),
        x_m=x_m,
        y_m=y_m,
        z_m=np.asarray(z_m, dtype=np.float64),
        habitat_covariate=np.asarray(habitat_covariate, dtype=np.float64),
    )


def build_schedule(cfg: StaticStationCfg, survey_duration_s: float) -> RecordingSchedule:
    """Build a :class:`~forest_acoustics.platforms.base.RecordingSchedule` from ``cfg``.

    ``cfg.occasions`` occasions are spaced evenly across
    ``[0, survey_duration_s)``, each lasting ``cfg.occasion_length_s``.
    ``duty_cycle`` is forced to ``1.0`` for ``cfg.recording == "continuous"``
    (continuous recording spends the whole occasion recording, regardless of
    any ``duty_cycle`` value carried in the config) and otherwise taken from
    ``cfg.duty_cycle``.
    """
    occasion_start_s = np.linspace(
        0.0, survey_duration_s, num=cfg.occasions, endpoint=False, dtype=np.float64
    )
    duty_cycle = 1.0 if cfg.recording == "continuous" else cfg.duty_cycle
    return RecordingSchedule(
        occasion_start_s=occasion_start_s,
        occasion_length_s=cfg.occasion_length_s,
        duty_cycle=duty_cycle,
    )


@dataclass
class StaticNetwork:
    """A fixed-location, non-moving network of static recording stations.

    Bundles the placed :class:`~forest_acoustics.simulation.records.StationLayout`,
    the :class:`~forest_acoustics.platforms.base.RecordingSchedule`, the
    shared :class:`~forest_acoustics.config.models.SensorCfg`, and the
    one-time deployment-disturbance *amplitude*.

    ``deploy_disturbance_db`` is carried here as an amplitude only: this
    module does not implement the behavioral effect of deployment on nearby
    calling animals. That effect belongs to the Milestone-6 disturbance
    module (:mod:`forest_acoustics.disturbance`), which will consume this
    field.
    """

    layout: StationLayout
    schedule: RecordingSchedule
    sensor: SensorCfg
    deploy_disturbance_db: float
    platform_type: str = "static"

    @classmethod
    def build(
        cls,
        cfg: StaticStationCfg,
        env: Environment,
        sm: SeedManager,
        survey_duration_s: float,
    ) -> StaticNetwork:
        """Construct a :class:`StaticNetwork` from config, environment, and seeds.

        Placement randomness is drawn from ``sm.generator("routing")``: static
        placement has no dedicated RNG stream of its own (see
        :data:`forest_acoustics.simulation.seeds.STREAM_NAMES`), and reusing
        the "routing" stream is documented here as the deliberate MVP choice,
        since station siting is the static-platform analogue of a UAV/UGV
        route-selection policy.
        """
        gen = sm.generator("routing")
        layout = place_stations(cfg, env, gen)
        schedule = build_schedule(cfg, survey_duration_s)
        return cls(
            layout=layout,
            schedule=schedule,
            sensor=cfg.sensor,
            deploy_disturbance_db=cfg.deploy_disturbance_db,
        )

"""Platform-independent latent ecological truth (corrective plan sections 4.1, 6).

The legacy pipelines each build their own site layout and then draw occupancy,
sources and calls *over that layout*
(``survey.py``, ``uav_survey.py``, ``ugv_survey.py``). Because the layouts
differ in size and position, the same master seed produces a different
ecological realization for each platform: different animals, in different
places, emitting different calls. Cross-platform comparisons are therefore
unpaired, and -- more seriously -- the platform configuration determines how
many animals exist in the landscape.

This module removes that coupling. One :class:`LatentTruth` is built per
(non-platform scenario combination, replication) over a platform-independent
:class:`~forest_acoustics.simulation.records.EcologicalSupport`, and every
platform observes it:

.. math::

    Y_p = O_p(T, \\Pi_p, \\Theta_p),
    \\qquad p \\in \\{\\mathrm{static}, \\mathrm{uav}, \\mathrm{ugv}\\}.

Reconstructibility
------------------
Experiment cells run in separate processes
(:func:`forest_acoustics.experiments.runner.run_experiment`), so truth cannot
simply be shared in memory. :func:`build_latent_truth` is instead a pure
function of the truth-relevant configuration, the master seed and the
replication id, and :func:`truth_config_digest` makes that dependency explicit
and testable: it hashes an *allowlist* of config subtrees and therefore cannot
accidentally acquire a dependency on a platform, budget or disturbance setting.
Two cells that differ only in platform produce the same ``truth_id`` and,
consequently, byte-identical truth.

Immutability
------------
Every array on a :class:`LatentTruth` is marked read-only. Platform disturbance
may derive a *new*, thinned call set (as
:func:`forest_acoustics.disturbance.suppression.apply_suppression` already
does), but it cannot mutate the shared baseline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from forest_acoustics.config import RunConfig, SpeciesConfig
from forest_acoustics.ecology.calling import generate_calls
from forest_acoustics.ecology.movement import drift_calls
from forest_acoustics.ecology.occupancy import assign_occupancy, occupancy_probability
from forest_acoustics.ecology.source import place_sources
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.simulation.records import CallSet, EcologicalSupport, SourcePopulation
from forest_acoustics.simulation.seeds import SeedManager

__all__ = [
    "LatentTruth",
    "build_ecological_support",
    "build_latent_truth",
    "truth_config_digest",
]

#: Config subtrees the latent truth is allowed to depend on. Everything else --
#: crucially ``platforms``, ``disturbance``, and the budget/sensor/area-scaling
#: knobs under ``experiment`` -- must leave the truth unchanged, which is the
#: property `tests/unit/test_truth.py` pins.
_TRUTH_CONFIG_KEYS: tuple[tuple[str, ...], ...] = (
    ("simulation", "duration_s"),
    ("simulation", "master_seed"),
    ("environment",),
    ("community",),
    ("experiment", "support"),
)


def _extract(config: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = config
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def truth_config_digest(cfg: RunConfig) -> str:
    """Hash the truth-relevant configuration subtrees.

    Deliberately an allowlist rather than "everything except X": a new platform
    or budget field then cannot silently start influencing the shared truth,
    because it would have to be added here explicitly.
    """
    resolved = cfg.model_dump(mode="json")
    selected = {"/".join(path): _extract(resolved, path) for path in _TRUTH_CONFIG_KEYS}
    canonical = json.dumps(selected, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_truth_id(cfg: RunConfig, replication_id: int) -> str:
    """Stable identifier shared by every platform observing the same truth."""
    payload = f"{truth_config_digest(cfg)}|{replication_id}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_ecological_support(cfg: RunConfig, env: Environment) -> EcologicalSupport:
    """Tessellate the landscape into platform-independent analysis cells.

    A cell-centred lattice at ``cfg.experiment.support.spacing_m`` pitch. The
    pitch is fixed rather than the count, so caller density does not vary with
    survey area (see :class:`~forest_acoustics.config.models.SupportCfg`).
    """
    support_cfg = cfg.experiment.support
    spacing_m = float(support_cfg.spacing_m)
    width_m = float(cfg.environment.width_m)
    height_m = float(cfg.environment.height_m)

    n_x = max(1, int(width_m // spacing_m))
    n_y = max(1, int(height_m // spacing_m))

    # Centre the lattice in the landscape so edge cells are not biased toward
    # the origin corner when the extent is not an exact multiple of the pitch.
    span_x = n_x * spacing_m
    span_y = n_y * spacing_m
    x0 = (width_m - span_x) / 2.0 + spacing_m / 2.0
    y0 = (height_m - span_y) / 2.0 + spacing_m / 2.0

    xs = x0 + spacing_m * np.arange(n_x, dtype=np.float64)
    ys = y0 + spacing_m * np.arange(n_y, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    x_m = np.ascontiguousarray(grid_x.ravel())
    y_m = np.ascontiguousarray(grid_y.ravel())

    return EcologicalSupport(
        site_id=np.arange(x_m.size, dtype=np.int64),
        x_m=x_m,
        y_m=y_m,
        ground_z_m=np.asarray(env.ground_elevation_m_at(x_m, y_m), dtype=np.float64),
        habitat_covariate=np.asarray(env.canopy_cover_at(x_m, y_m), dtype=np.float64),
        canopy_height_m=np.asarray(env.canopy_height_m_at(x_m, y_m), dtype=np.float64),
        spacing_m=spacing_m,
    )


@dataclass(frozen=True)
class LatentTruth:
    """One platform-independent ecological realization.

    Attributes
    ----------
    environment:
        The landscape every platform in the comparison group surveys.
    ecological_support:
        The analysis cells occupancy and sources are defined over.
    z_true, psi_true:
        Realized occupancy and its probability, shape ``(S, J_T)``.
    sources:
        The caller population; ``sources.site_id`` indexes the support.
    calls:
        Undisturbed emitted calls, already carrying any movement drift.
    call_site_id:
        Support cell of each call's (drifted) emission position. Used for
        source-centred evaluation only -- never to decide which receiver may
        hear a call, which is the legacy defect this model removes.
    species_ids:
        Guild ids, in the order indexing the first axis of ``z_true``.
    truth_id:
        Identifier shared by every platform observing this realization.
    """

    environment: Environment
    ecological_support: EcologicalSupport
    z_true: np.ndarray
    psi_true: np.ndarray
    sources: SourcePopulation
    calls: CallSet
    call_site_id: np.ndarray
    species_ids: list[str]
    truth_id: str

    def __post_init__(self) -> None:
        for array in (self.z_true, self.psi_true, self.call_site_id):
            array.setflags(write=False)
        for record in (self.sources, self.calls):
            for value in vars(record).values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)

    @property
    def n_support_sites(self) -> int:
        return self.ecological_support.n_sites


def build_latent_truth(
    cfg: RunConfig,
    sm: SeedManager,
    *,
    env: Environment | None = None,
) -> LatentTruth:
    """Build the shared latent truth for one replication.

    ``sm`` must be a replication-level :class:`SeedManager` (i.e. the result of
    :meth:`SeedManager.replication`), so that replications are independent.

    All draws come from the ``truth/*`` RNG namespaces, which are disjoint from
    every ``platform/*`` namespace: platforms share the truth but never share
    observation draws.

    Args:
        cfg: the resolved run configuration.
        sm: replication-level seed manager.
        env: an already-built environment, if the caller has one. Built from
            ``truth/landscape`` otherwise.
    """
    if env is None:
        env = build_environment(cfg, sm, gen=sm.stream("truth/landscape"))

    if cfg.community.species_config is None:
        raise ValueError("build_latent_truth requires cfg.community.species_config to be set")

    support = build_ecological_support(cfg, env)
    species = SpeciesConfig.from_yaml(cfg.community.species_config)

    # One generator for occupancy and source placement, matching the legacy
    # ordering contract (`survey.py` documents why these share a stream).
    g_occurrence = sm.stream("truth/occurrence")
    z_true = assign_occupancy(species, support.habitat_covariate, g_occurrence)
    psi_true = np.stack(
        [occupancy_probability(guild, support.habitat_covariate) for guild in species.guilds]
    )
    sources = place_sources(species, support, z_true, env, g_occurrence)

    calls = generate_calls(
        species,
        sources,
        0.0,
        float(cfg.simulation.duration_s),
        sm.stream("truth/calls"),
        temporal_regime=cfg.community.temporal_regime,
    )

    # Movement is part of the truth, not of any platform's observation: drifting
    # it once here is what stops each platform from drawing its own headings
    # over its own (differently sized) source population.
    speed_m_per_day = float(cfg.community.movement_speed_m_per_day)
    if speed_m_per_day > 0.0 and len(calls) > 0:
        calls = drift_calls(
            calls,
            n_sources=len(sources.source_id),
            speed_m_per_day=speed_m_per_day,
            gen=sm.stream("truth/movement"),
            width_m=float(cfg.environment.width_m),
            height_m=float(cfg.environment.height_m),
        )

    call_site_id = (
        support.site_index_at(calls.x_m, calls.y_m)
        if len(calls) > 0
        else np.empty(0, dtype=np.int64)
    )

    replication_id = 0 if sm.replication_id is None else sm.replication_id
    return LatentTruth(
        environment=env,
        ecological_support=support,
        z_true=np.ascontiguousarray(z_true),
        psi_true=np.ascontiguousarray(psi_true),
        sources=sources,
        calls=calls,
        call_site_id=call_site_id,
        species_ids=[g.id for g in species.guilds],
        truth_id=make_truth_id(cfg, replication_id),
    )


def cached_latent_truth(cfg: RunConfig, sm: SeedManager) -> LatentTruth:
    """:func:`build_latent_truth` with a one-entry in-process cache.

    Cells run in separate processes, so the cache only helps when several
    platforms are simulated in one process. Size 1 is deliberate: a truth at
    the program's largest scenario holds on the order of 10^5 calls.
    """
    key = (truth_config_digest(cfg), sm.master_seed, sm.replication_id)
    cached = getattr(cached_latent_truth, "_entry", None)
    if cached is not None and cached[0] == key:
        truth: LatentTruth = cached[1]
        return truth
    truth = build_latent_truth(cfg, sm)
    cached_latent_truth._entry = (key, truth)  # type: ignore[attr-defined]
    return truth

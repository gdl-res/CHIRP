"""Minimal run-state container for the simulation engine.

Milestone 1 scope
------------------
This module is intentionally trivial: :class:`RunState` only carries the
identifiers and resolved configuration needed to tie together
config -> seeds -> IO -> provenance for a single run. It does not yet model
per-timestep simulation state (environment fields, ecological state, event
queues, disturbance fields, ...); those arrive with the discrete-event
engine in later milestones (see CLAUDE.md "Simulation engine").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from forest_acoustics.config import RunConfig


@dataclass
class RunState:
    """Plain-dataclass container describing one simulation run.

    Attributes
    ----------
    run_id:
        Stable identifier for this run, derived deterministically from the
        resolved configuration (see :func:`forest_acoustics.simulation.engine.make_run_id`).
    output_dir:
        Root output directory for this run's provenance and result files.
    config:
        The fully resolved :class:`~forest_acoustics.config.RunConfig` this
        run was executed with.
    scenario_id:
        Identifier for the scenario represented by ``config``. For
        Milestone 1 this is equal to ``run_id`` (one scenario per run); a
        future experiment-matrix layer may assign distinct scenario IDs to
        multiple runs sharing infrastructure.
    """

    run_id: str
    output_dir: Path
    config: RunConfig
    scenario_id: str
    enabled_platforms: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)

    def platform_config(self, platform: str) -> object:
        """Return the per-platform config section for ``platform``.

        ``platform`` must be one of ``"static"``, ``"uav"``, ``"ugv"``
        (matching the attribute names on :class:`~forest_acoustics.config.PlatformsCfg`).
        """
        return getattr(self.config.platforms, platform)

"""Shared platform interface and recording-schedule primitives.

This module defines the seam that later milestones extend: Milestone 3 (UAV)
and Milestone 4 (UGV) platforms are expected to satisfy :class:`Platform` and
to add their own mission/route/energy methods on top of it, without breaking
the attributes fixed here.

:class:`Platform` is intentionally minimal for Milestone 2. Static stations
(:class:`forest_acoustics.platforms.static.StaticNetwork`) do not move, carry
no routing/energy-during-transit model, and are fully described by a fixed
site layout and a recording schedule. UAV/UGV platforms will need additional
attributes/methods (waypoint motion, endurance, routing) that this protocol
does not yet require; extend it (do not replace it) when those milestones
land.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig, SensorCfg

__all__ = ["Platform", "RecordingSchedule", "resolved_policy"]


def resolved_policy(cfg: RunConfig, platform: str) -> str:
    """The site-selection policy ``platform`` will actually use under ``cfg``.

    Result tables previously recorded a literal ``"none"`` in their ``policy``
    column for every run, which made it impossible to tell a coverage-routed
    survey from a randomly-routed one after the fact (corrective plan section
    4.9). This reads the resolved configuration instead.

    Static stations have no route, so their policy is the *placement* rule that
    decides where the network is sited -- the closest analogue, and the thing a
    within-platform design study would vary.

    ``platforms.<p>.overrides`` is applied before reading, via the same
    ``prepare_platform_cfg`` the adapters use. Reading the YAML alone reports
    the file's default rather than the policy the run actually used, so a
    manifest that sweeps ``route_policy`` as a factor recorded one constant
    value for every level -- which is exactly the case this column exists to
    distinguish. (Observed in ``results/core_v3/core_d_ugv_opportunity``, where
    all 3240 ``random`` and 540 ``stratified`` rows reported ``"coverage"``.)

    Returns ``"unavailable"`` when the platform's config file is not set, which
    is the stub path's situation rather than an error.
    """
    from forest_acoustics.config.models import StaticStationCfg, UAVCfg, UGVCfg
    from forest_acoustics.platforms.budget import prepare_platform_cfg

    platform_cfg = getattr(cfg.platforms, platform, None)
    path = getattr(platform_cfg, "config", None)
    if path is None:
        return "unavailable"

    if platform == "static":
        static_cfg = prepare_platform_cfg("static", StaticStationCfg.from_yaml(path), cfg)
        return str(static_cfg.placement)
    if platform == "uav":
        uav_cfg = prepare_platform_cfg("uav", UAVCfg.from_yaml(path), cfg)
        return str(uav_cfg.route_policy)
    if platform == "ugv":
        ugv_cfg = prepare_platform_cfg("ugv", UGVCfg.from_yaml(path), cfg)
        return str(ugv_cfg.route_policy)
    return "unavailable"


@runtime_checkable
class Platform(Protocol):
    """Minimal shared interface for every sensing platform.

    Every concrete platform (static, and later UAV/UGV) must expose at
    least:

    Attributes
    ----------
    platform_type:
        A short, lowercase tag (``"static"``, ``"uav"``, ``"ugv"``, ...)
        recorded in output-record provenance
        (see the ``platform_type`` field of the observation-record schema
        described in ``CLAUDE.md``).
    sensor:
        The :class:`~forest_acoustics.config.models.SensorCfg` describing the
        microphone(s) this platform carries.
    """

    platform_type: str
    sensor: SensorCfg


@dataclass
class RecordingSchedule:
    """A sequence of recording occasions within a survey.

    Attributes
    ----------
    occasion_start_s:
        Nominal start time of each occasion, seconds since simulation start;
        shape ``(K,)``.
    occasion_length_s:
        Wall-clock duration of one occasion, in seconds (> 0).
    duty_cycle:
        Fraction of each occasion actually spent recording, unitless in
        ``(0, 1]``. For continuous recording this is always ``1.0``; for
        scheduled recording it is taken from
        :attr:`~forest_acoustics.config.models.StaticStationCfg.duty_cycle`.
    """

    occasion_start_s: np.ndarray
    occasion_length_s: float
    duty_cycle: float

    @property
    def n_occasions(self) -> int:
        """Number of scheduled recording occasions (``K``)."""
        return len(self.occasion_start_s)

    def total_recording_time_s(self) -> float:
        """Total actual (duty-cycle-adjusted) recording time, in seconds.

        ``n_occasions * occasion_length_s * duty_cycle``.
        """
        return self.n_occasions * self.occasion_length_s * self.duty_cycle

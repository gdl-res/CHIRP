"""The platform-adapter contract for the corrected survey pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.environment import Environment
    from forest_acoustics.routing.base import RoutePolicy
    from forest_acoustics.simulation.records import CallSet, ReceiverIntervals
    from forest_acoustics.simulation.seeds import SeedManager
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = ["PlatformAdapter", "PlatformPlan", "get_adapter", "route_policy_for"]


def route_policy_for(name: str, env: Environment, x_m: np.ndarray, y_m: np.ndarray) -> RoutePolicy:
    """Build a route policy, supplying the strata the stratified one needs.

    ``StratifiedPolicy`` falls back to a uniformly random order when it is given
    no strata, so constructing it by name alone makes ``route_policy:
    stratified`` silently identical to ``route_policy: random`` -- a policy that
    reports itself as habitat-stratified while stratifying nothing. Supplying
    the habitat class of each candidate waypoint is what makes the name true.

    The strata are supplied as a *function of the coordinates*, not as an array
    built from ``x_m``/``y_m`` here. A mission routes its remaining reachable
    candidates, which is a smaller set than this layout on every sortie after
    the first -- and smaller even on the first whenever the traversability
    graph excludes a candidate. An array built against the full layout is
    misaligned for all of those calls, which is what made ``route_policy:
    stratified`` unusable outside the one case where a single sortie covered
    every reachable site. Deferring the lookup makes the alignment structural.

    ``habitat_class_at`` is a pure grid lookup and consumes no randomness, so
    deferring it does not move any seed stream.

    Only the stratified policy takes strata; the others are constructed as
    before, so behavior is unchanged for every configuration that does not ask
    for stratification.
    """
    from forest_acoustics.routing import make_policy

    if name != "stratified":
        return make_policy(name)

    def _strata_at(sample_x_m: np.ndarray, sample_y_m: np.ndarray) -> np.ndarray:
        return np.asarray(env.habitat_class_at(sample_x_m, sample_y_m))

    return make_policy(name, strata_fn=_strata_at)


@dataclass
class PlatformPlan:
    """A platform's realized sampling design for one replication.

    Attributes
    ----------
    intervals:
        Every receiver interval, including presence-only ones. The matcher
        consumes only ``intervals.recording``; the disturbance model sees all
        of them.
    operational:
        Operational-metric scalars (distance, energy, sorties, ...).
    infeasible_reason:
        Set when the platform could not be deployed at all -- e.g. a UGV whose
        base sits on impassable terrain. An explicit outcome, never a crash and
        never a silently-empty survey.
    """

    intervals: ReceiverIntervals
    operational: dict[str, float] = field(default_factory=dict)
    infeasible_reason: str | None = None

    def __post_init__(self) -> None:
        # Recording time is charged for, so it has to be on the plan before the
        # plan is priced. The survey adds the same tally later for reporting,
        # but `plan_within_budget` runs first: without this, a mobile platform
        # was billed for transit and settling but not for the hours it spent
        # hovering or sitting on station recording -- which understated UAV
        # active time by ~11 h out of 11.6 h in the Stage-B pilot, and left
        # `realized_recorded_audio_h` (and so the `equal_recorded_audio` cap)
        # identically zero for every platform.
        self.operational.setdefault(
            "nominal_recording_time_s", float(self.intervals.recording.total_recording_time_s())
        )


class PlatformAdapter(Protocol):
    """What a platform must provide to the corrected pipeline."""

    platform: str

    #: Whether reducing the number of coverage passes reduces this platform's
    #: resource use. True for mobile platforms, where each pass is a fresh set
    #: of sorties to launch, supervise and recover. False for a static network,
    #: whose stations stay deployed for the whole window however many recording
    #: occasions the schedule defines -- turning its occasions down would change
    #: the detection history without returning any budget.
    pass_budget_lever: bool

    def native_effort(self, cfg: RunConfig) -> int:
        """This platform's own spatial effort, before any budget cap.

        Station count for a static network, candidate-waypoint count for a
        mobile platform.
        """
        ...

    def plan(
        self,
        cfg: RunConfig,
        sm: SeedManager,
        truth: LatentTruth,
        *,
        effort: int | None = None,
        max_passes: int | None = None,
    ) -> PlatformPlan:
        """Plan this platform's survey over the shared truth's landscape.

        Args:
            effort: override for :meth:`native_effort` -- the *spatial* lever.
                ``None`` plans the platform's native survey.
            max_passes: cap on coverage passes -- the *temporal* lever. Only
                meaningful when :attr:`pass_budget_lever` is set.

        Both are driven by
        :func:`forest_acoustics.platforms.budget_v2.plan_within_budget`, which
        needs two levers because the spatial one alone is not monotone: cutting
        a mobile platform's waypoints shortens each pass, so more passes fit the
        calendar and the sortie count can *rise*.
        """
        ...

    def disturb(
        self,
        cfg: RunConfig,
        sm: SeedManager,
        truth: LatentTruth,
        intervals: ReceiverIntervals,
    ) -> tuple[CallSet, np.ndarray]:
        """Apply behavioral disturbance to the shared truth's calls.

        Returns the surviving calls together with their indices in
        ``truth.calls``. Those indices are load-bearing: they key the per-pair
        randomness, so a suppressed call must not shift its neighbours' draws.

        Must never mutate ``truth.calls`` -- the shared baseline is read-only.
        """
        ...


def get_adapter(platform: str) -> PlatformAdapter:
    """Return the adapter for ``platform``."""
    from .static import StaticAdapter
    from .uav import UAVAdapter
    from .ugv import UGVAdapter

    adapters: dict[str, PlatformAdapter] = {
        "static": StaticAdapter(),
        "uav": UAVAdapter(),
        "ugv": UGVAdapter(),
    }
    try:
        return adapters[platform]
    except KeyError:
        raise ValueError(
            f"Unknown platform {platform!r}; expected one of {sorted(adapters)}"
        ) from None


def undisturbed(truth: LatentTruth) -> tuple[CallSet, np.ndarray]:
    """The identity disturbance: every call survives, with its own index."""
    return truth.calls, np.arange(len(truth.calls), dtype=np.int64)

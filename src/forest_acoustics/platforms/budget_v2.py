"""Plan a survey that actually fits inside its budget.

The legacy model computed an affordable unit count in closed form *before*
planning, which only works when cost is a linear function of that count. Once
resources are charged against what a platform realizes -- sorties actually
flown, hours actually supervised, stations actually lost -- no closed form
exists: the number of sorties a UAV flies depends on how long a coverage pass
takes, which depends on how many waypoints it has, which is the very quantity
being solved for.

So this searches instead: plan at an effort level, price the realized survey,
and reduce effort until the cap holds.

Non-monotonicity
----------------
Resource use is *not* monotone in effort, which is why this is a scan and not a
bisection. Cutting a UAV's waypoints shortens a coverage pass, so more passes
fit in the calendar window, so the platform may fly *more* sorties and consume
*more* supervision labour than it did with more waypoints. A bisection would
silently land in a local pocket. The scan evaluates a descending ladder and
takes the largest feasible rung, which is conservative in the honest direction:
it can leave budget unspent, but it cannot report a survey that exceeds the cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from forest_acoustics.platforms.resources import (
    RealizedResources,
    budget_cap,
    realized_resources,
    realized_value,
)

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.simulation.adapters.base import PlatformAdapter, PlatformPlan
    from forest_acoustics.simulation.seeds import SeedManager
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = ["BudgetedPlan", "plan_within_budget"]

#: Maximum number of effort levels priced before giving up on a finer fit.
#: Bounds the planning cost for a large static network while still landing
#: within one unit of the cap for the small counts mobile platforms use.
_MAX_EVALUATIONS = 24


@dataclass
class BudgetedPlan:
    """A realized plan together with what it consumed and what was requested."""

    plan: PlatformPlan
    resources: RealizedResources
    requested_effort: int
    realized_effort: int
    capped_quantity: str | None
    cap_value: float
    infeasible_reason: str | None = None

    def as_dict(self) -> dict[str, float]:
        """Resource and effort columns for the replication-metrics row."""
        row = self.resources.as_dict()
        row["requested_effort"] = float(self.requested_effort)
        row["realized_effort"] = float(self.realized_effort)
        row["budget_cap_value"] = self.cap_value
        row["budget_utilization"] = (
            realized_value(self.resources, self.capped_quantity) / self.cap_value
            if self.capped_quantity and self.cap_value > 0
            else float("nan")
        )
        return row


def _effort_ladder(native: int) -> list[int]:
    """Effort levels to price, largest first.

    Every level down to 1 when that is cheap enough to enumerate; otherwise a
    geometrically-thinned ladder that always includes the native level and 1.
    """
    if native <= _MAX_EVALUATIONS:
        return list(range(native, 0, -1))

    ladder: list[int] = []
    ratio = (1.0 / native) ** (1.0 / (_MAX_EVALUATIONS - 1))
    value = float(native)
    for _ in range(_MAX_EVALUATIONS):
        level = max(1, int(round(value)))
        if level not in ladder:
            ladder.append(level)
        value *= ratio
    if ladder[-1] != 1:
        ladder.append(1)
    return ladder


def plan_within_budget(
    adapter: PlatformAdapter,
    cfg: RunConfig,
    sm: SeedManager,
    truth: LatentTruth,
) -> BudgetedPlan:
    """Plan ``adapter``'s survey at the largest effort its budget allows.

    With no realized cap configured (``equal_calendar_time`` and every legacy
    proxy) this plans once at the native effort and only *reports* the resources,
    leaving behavior identical to an unbudgeted run.
    """
    native = adapter.native_effort(cfg)
    cap = budget_cap(cfg)

    if cap is None:
        plan = adapter.plan(cfg, sm, truth)
        return BudgetedPlan(
            plan=plan,
            resources=realized_resources(adapter.platform, plan.operational, cfg),
            requested_effort=native,
            realized_effort=native,
            capped_quantity=None,
            cap_value=float("nan"),
            infeasible_reason=plan.infeasible_reason,
        )

    quantity, cap_value = cap
    smallest: tuple[PlatformPlan, RealizedResources, int, float] | None = None
    # An affordable plan that samples nothing (an unreachable UGV target set,
    # say) is affordable only because it does no work. It is a last resort, not
    # a solution -- keep looking for one that actually surveys.
    degenerate: tuple[PlatformPlan, RealizedResources, int] | None = None

    for effort, max_passes in _attempts(adapter, cfg, sm, truth, native):
        plan = adapter.plan(cfg, sm, truth, effort=effort, max_passes=max_passes)
        resources = realized_resources(adapter.platform, plan.operational, cfg)
        realized = realized_value(resources, quantity)

        if realized <= cap_value:
            if plan.infeasible_reason is None:
                return BudgetedPlan(
                    plan=plan,
                    resources=resources,
                    requested_effort=native,
                    realized_effort=effort,
                    capped_quantity=quantity,
                    cap_value=cap_value,
                )
            if degenerate is None:
                degenerate = (plan, resources, effort)
        if smallest is None or realized < smallest[3]:
            smallest = (plan, resources, effort, realized)

    if degenerate is not None:
        plan, resources, effort = degenerate
        return BudgetedPlan(
            plan=plan,
            resources=resources,
            requested_effort=native,
            realized_effort=effort,
            capped_quantity=quantity,
            cap_value=cap_value,
            infeasible_reason=plan.infeasible_reason,
        )

    # Nothing fits: an explicit outcome, never a rounded-up effort that quietly
    # exceeds the cap (corrective plan section 9.5). The reported plan is the
    # cheapest one tried, so the overrun quoted is the best case.
    assert smallest is not None
    plan, resources, effort, realized = smallest
    return BudgetedPlan(
        plan=plan,
        resources=resources,
        requested_effort=native,
        realized_effort=effort,
        capped_quantity=quantity,
        cap_value=cap_value,
        infeasible_reason=(
            f"{adapter.platform} cannot fit the {quantity} cap: its cheapest "
            f"feasible-to-plan configuration realizes {realized:.4g} against a "
            f"cap of {cap_value:.4g}"
        ),
    )


def _attempts(
    adapter: PlatformAdapter,
    cfg: RunConfig,
    sm: SeedManager,
    truth: LatentTruth,
    native: int,
) -> list[tuple[int, int | None]]:
    """``(spatial effort, pass cap)`` levels to price, most-expensive first.

    Two levers, searched in the order an operator would actually give things up:

    1. **Temporal** -- fly the same coverage but repeat it fewer times. Resource
       use *is* monotone in pass count at fixed waypoints, and this is the lever
       that dominates mobile cost, so it is spent first and alone rescues the
       case where cutting waypoints backfires.
    2. **Spatial** -- visit fewer sites, at the minimum pass count. Only reached
       when a single pass over the full candidate set is still unaffordable.
    """
    if not adapter.pass_budget_lever:
        return [(effort, None) for effort in _effort_ladder(native)]

    probe = adapter.plan(cfg, sm, truth, effort=native)
    natural_passes = max(1, int(probe.operational.get("n_passes", 1) or 1))

    attempts: list[tuple[int, int | None]] = [
        (native, passes) for passes in _effort_ladder(natural_passes)
    ]
    # Spatial descent, holding passes at one. `native` is already covered by the
    # last temporal rung, so start below it.
    attempts.extend((effort, 1) for effort in _effort_ladder(native) if effort != native)
    return attempts

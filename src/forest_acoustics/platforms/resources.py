"""Realized cost, labour and audio accounting, and the caps enforced on them.

Why this replaces the proxies
-----------------------------
The legacy budget model (:mod:`forest_acoustics.platforms.budget`) equalized a
scalar *proxy* by scaling one unit count before the survey ran. Two consequences
made its labels stronger than what it enforced (corrective plan section 4.3):

- ``equal_cost`` priced a "unit" identically for a reusable robot and a single
  waypoint visit, so a UAV that flew a hundred sorties cost the same as one that
  flew one;
- ``equal_labor`` constrained static deployment labour only. Mobile per-sortie
  labour -- launch, supervision, battery service, recovery -- was not charged at
  all, so repeated sorties were free in the very budget meant to price them.

Here the accounting runs on what the platform *actually did* (realized sorties,
active time, recorded hours, stations lost), and the cap is enforced by reducing
effort until it holds. The distinction that drives the comparison is structural,
not numeric: static labour scales with the number of *sites*, mobile labour with
the number of *sorties*, and a robot's capital is amortized while a recorder's
is consumed.

The rate constants themselves are exploratory placeholders -- see
:class:`~forest_acoustics.config.models.PlatformResourceRatesCfg`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forest_acoustics.config.models import (
        PlatformResourceRatesCfg,
        ResourceModelCfg,
        RunConfig,
    )

__all__ = [
    "CostBreakdown",
    "LaborBreakdown",
    "RealizedResources",
    "budget_cap",
    "realized_resources",
]


@dataclass(frozen=True)
class CostBreakdown:
    """Total survey cost, decomposed per corrective plan section 9.1."""

    capital: float = 0.0
    operation: float = 0.0
    labor: float = 0.0
    transport: float = 0.0
    maintenance: float = 0.0
    attrition: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.capital
            + self.operation
            + self.labor
            + self.transport
            + self.maintenance
            + self.attrition
        )

    def as_dict(self, prefix: str = "cost_") -> dict[str, float]:
        return {
            f"{prefix}capital": self.capital,
            f"{prefix}operation": self.operation,
            f"{prefix}labor": self.labor,
            f"{prefix}transport": self.transport,
            f"{prefix}maintenance": self.maintenance,
            f"{prefix}attrition": self.attrition,
            f"{prefix}total": self.total,
        }


@dataclass(frozen=True)
class LaborBreakdown:
    """Human person-hours, decomposed per corrective plan section 9.1.

    Kept separate from cost rather than folded into it: labour availability and
    money are different binding constraints, and a survey can be affordable but
    unstaffable. Cost *does* include a priced labour term, but the labour cap is
    enforced on these hours directly.
    """

    setup_h: float = 0.0
    deployment_h: float = 0.0
    supervision_h: float = 0.0
    service_h: float = 0.0
    recovery_h: float = 0.0
    retrieval_h: float = 0.0

    @property
    def total_h(self) -> float:
        return (
            self.setup_h
            + self.deployment_h
            + self.supervision_h
            + self.service_h
            + self.recovery_h
            + self.retrieval_h
        )

    def as_dict(self, prefix: str = "labor_") -> dict[str, float]:
        return {
            f"{prefix}setup_h": self.setup_h,
            f"{prefix}deployment_h": self.deployment_h,
            f"{prefix}supervision_h": self.supervision_h,
            f"{prefix}service_h": self.service_h,
            f"{prefix}recovery_h": self.recovery_h,
            f"{prefix}retrieval_h": self.retrieval_h,
            f"{prefix}total_h": self.total_h,
        }


@dataclass(frozen=True)
class RealizedResources:
    """What one realized survey actually consumed."""

    cost: CostBreakdown
    labor: LaborBreakdown
    calendar_time_s: float
    recorded_audio_h: float
    active_time_h: float

    def as_dict(self) -> dict[str, float]:
        row = {
            "realized_cost": self.cost.total,
            "realized_labor_h": self.labor.total_h,
            "realized_calendar_time_s": self.calendar_time_s,
            "realized_recorded_audio_h": self.recorded_audio_h,
            "realized_active_time_h": self.active_time_h,
        }
        row.update(self.cost.as_dict())
        row.update(self.labor.as_dict())
        return row


def _on_foot_access_h(run_cfg: RunConfig, resources: ResourceModelCfg) -> float:
    """Person-hours for one round trip to a site, on foot.

    Scales with landscape width and with the same terrain difficulty the UGV
    faces, so that "large and hard to walk" raises static labour rather than
    being free. Uses the legacy
    :func:`forest_acoustics.platforms.budget.terrain_slowdown` so the two models
    disagree about magnitudes but not about direction.
    """
    from forest_acoustics.platforms.budget import terrain_slowdown

    round_trip_m = 2.0 * resources.access_fraction * float(run_cfg.environment.width_m)
    return round_trip_m / resources.walk_speed_ms / 3600.0 * terrain_slowdown(run_cfg)


def _labor(
    platform: str,
    rates: PlatformResourceRatesCfg,
    *,
    n_units: float,
    n_sorties: float,
    active_time_h: float,
    recorded_audio_h: float,
    access_h: float,
) -> LaborBreakdown:
    """Assemble the labour terms.

    The one structural asymmetry that matters: ``n_units`` is the number of
    *stations* for static (each hand-placed and later retrieved) but the number
    of *sorties* for mobile platforms (each launched, serviced and recovered).
    Charging mobile deployment per site instead would make repeated sorties free
    -- exactly the legacy defect.
    """
    deployment_h = n_units * (rates.deployment_h_per_unit + access_h)
    retrieval_h = n_units * (rates.retrieval_h_per_unit + access_h)
    return LaborBreakdown(
        setup_h=rates.setup_h,
        deployment_h=deployment_h,
        supervision_h=rates.supervision_fraction * active_time_h,
        service_h=rates.service_h_per_sortie * n_sorties,
        recovery_h=rates.data_handling_h_per_recorded_h * recorded_audio_h,
        retrieval_h=retrieval_h,
    )


def realized_resources(
    platform: str,
    operational: dict[str, float],
    run_cfg: RunConfig,
) -> RealizedResources:
    """Price one realized survey from its operational tallies.

    Args:
        platform: ``"static"``, ``"uav"`` or ``"ugv"``.
        operational: the realized tallies from a
            :class:`~forest_acoustics.simulation.adapters.base.PlatformPlan`.
            Missing keys are treated as zero, so a platform that does not report
            a quantity (a static network has no sorties) is not charged for it.
        run_cfg: the resolved run configuration, supplying the rates, the
            landscape extent and the survey window.
    """
    resources = run_cfg.experiment.resources
    rates = resources.for_platform(platform)

    def tally(key: str) -> float:
        value = operational.get(key, 0.0)
        return 0.0 if value != value else float(value)  # NaN -> 0

    recorded_audio_h = tally("nominal_recording_time_s") / 3600.0

    if platform == "static":
        # Every station records simultaneously for the whole window, so the
        # "active hours" a technician could be charged supervision for are not
        # station-hours -- nobody attends a deployed recorder.
        n_units = tally("n_stations")
        n_sorties = 0.0
        active_time_h = float(run_cfg.simulation.duration_s) / 3600.0
        units_lost = tally("stations_lost")
    else:
        n_units = tally("n_sorties")
        n_sorties = n_units
        # Time the vehicle is actually working: transit plus everything it does
        # on station. Recording time is included because a hovering UAV is still
        # flying, and a supervising pilot is still present.
        active_time_h = (
            tally("flight_time_s")
            + tally("travel_time_s")
            + tally("settling_time_s")
            + tally("nominal_recording_time_s")
        ) / 3600.0
        units_lost = 0.0

    access_h = (
        _on_foot_access_h(run_cfg, resources) if rates.on_foot_access else 0.0
    )
    labor = _labor(
        platform,
        rates,
        n_units=n_units,
        n_sorties=n_sorties,
        active_time_h=active_time_h,
        recorded_audio_h=recorded_audio_h,
        access_h=access_h,
    )

    # Capital: static hardware count scales with stations; a mobile platform
    # buys one vehicle however many sorties it flies. That, plus amortization,
    # is what stops one robot and one waypoint being the same economic unit.
    capital_units = n_units if platform == "static" else 1.0
    cost = CostBreakdown(
        capital=rates.capital_cost * rates.amortization_fraction * capital_units,
        operation=rates.operating_cost_per_active_h * active_time_h,
        labor=rates.operator_cost_per_h * labor.total_h,
        transport=rates.transport_cost,
        maintenance=rates.maintenance_cost_per_active_h * active_time_h,
        attrition=rates.attrition_cost_per_unit * units_lost,
    )

    return RealizedResources(
        cost=cost,
        labor=labor,
        calendar_time_s=float(run_cfg.simulation.duration_s),
        recorded_audio_h=recorded_audio_h,
        active_time_h=active_time_h,
    )


#: Budget types enforced as hard caps on realized resources, mapped to the
#: `RealizedResources` attribute they cap and the `ResourceModelCfg` field
#: holding the limit. Budget types absent here impose no realized cap.
_CAPPED_BUDGETS: dict[str, tuple[str, str]] = {
    "equal_total_cost": ("cost_total", "max_cost"),
    "equal_human_labor": ("labor_total_h", "max_labor_h"),
    "equal_recorded_audio": ("recorded_audio_h", "max_recorded_audio_h"),
}


def budget_cap(run_cfg: RunConfig) -> tuple[str, float] | None:
    """The realized quantity this run caps, and its limit.

    Returns ``None`` for budget types that impose no realized cap --
    ``equal_calendar_time`` (already enforced by the shared
    ``simulation.duration_s``) and every legacy proxy.
    """
    entry = _CAPPED_BUDGETS.get(run_cfg.experiment.budget_type.value)
    if entry is None:
        return None
    quantity, cap_field = entry
    return quantity, float(getattr(run_cfg.experiment.resources, cap_field))


def realized_value(resources: RealizedResources, quantity: str) -> float:
    """Read the capped quantity named by :func:`budget_cap` off a result."""
    if quantity == "cost_total":
        return resources.cost.total
    if quantity == "labor_total_h":
        return resources.labor.total_h
    if quantity == "recorded_audio_h":
        return resources.recorded_audio_h
    raise ValueError(f"unknown capped quantity {quantity!r}")

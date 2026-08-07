"""UGV adapter for the corrected survey pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.config.models import TraversabilityCfg, UGVCfg
from forest_acoustics.environment import build_traversability_graph
from forest_acoustics.platforms.budget import prepare_platform_cfg
from forest_acoustics.platforms.ugv import (
    UGVBaseUnplaceableError,
    UGVMission,
    plan_mission,
)
from forest_acoustics.simulation.receivers import empty_intervals, ugv_intervals
from forest_acoustics.simulation.records import StationLayout
from forest_acoustics.simulation.sortie import n_sorties_in_window

from .base import PlatformPlan, route_policy_for, undisturbed


def _approach_radius_m(cfg: RunConfig) -> float | None:
    """Approach radius, or ``None`` when approach exposure is inactive.

    Only the corrected disturbance model consumes approach segments; the
    legacy kernel represents approach by shifting an onset instead, so
    emitting them there would double-count.
    """
    if not (cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression):
        return None
    if cfg.disturbance.model != "trajectory_state":
        return None
    return float(cfg.disturbance.approach_radius_m or cfg.disturbance.radius_m)

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.environment import Environment
    from forest_acoustics.simulation.records import (
        CallSet,
        EcologicalSupport,
        ReceiverIntervals,
    )
    from forest_acoustics.simulation.seeds import SeedManager
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = ["UGVAdapter"]


def _realized_params(cfg_ugv: UGVCfg) -> dict[str, float]:
    """The swept UGV parameters, as actually applied to this mission.

    The payload sweep interpolates the sensor between the equal-sensor
    reference and the payload-realistic array, so the realized sensor values
    have to be reported per level rather than inferred from the requested
    interpolation weight. ``sensor_gain_db_total`` is the whole SNR bonus the
    detection model applies: the array gain (which
    :func:`forest_acoustics.sensors.microphone.array_gain_db` gates off
    entirely at ``array_size == 1``) plus the continuous payload-mass term.
    """
    array_gain_db = cfg_ugv.sensor.array_gain_db if cfg_ugv.sensor.array_size > 1 else 0.0
    quality_db = cfg_ugv.sensor_quality_gain_per_kg * cfg_ugv.payload_mass_kg
    return {
        "realized_dwell_s": float(cfg_ugv.dwell_s),
        "realized_settling_time_s": float(cfg_ugv.settling_time_s),
        "realized_payload_mass_kg": float(cfg_ugv.payload_mass_kg),
        "realized_sensor_quality_gain_per_kg": float(cfg_ugv.sensor_quality_gain_per_kg),
        "realized_sensor_self_noise_db": float(cfg_ugv.sensor.self_noise_db),
        "realized_sensor_array_size": float(cfg_ugv.sensor.array_size),
        "realized_sensor_array_gain_db": float(array_gain_db),
        "realized_sensor_gain_db_total": float(array_gain_db + quality_db),
        "realized_mast_height_m": float(cfg_ugv.mast_height_m),
    }


class UGVAdapter:
    """Slow, long-endurance ground traverses constrained by a traversability graph."""

    platform = "ugv"
    #: Each pass is a fresh tour to deploy, service and recover.
    pass_budget_lever = True

    def _prepared_cfg(self, cfg: RunConfig) -> UGVCfg:
        if cfg.platforms.ugv.config is None:
            raise ValueError("the ugv platform requires platforms.ugv.config to be set")
        return prepare_platform_cfg("ugv", UGVCfg.from_yaml(cfg.platforms.ugv.config), cfg)

    def native_effort(self, cfg: RunConfig) -> int:
        return int(self._prepared_cfg(cfg).n_waypoints)

    def plan(
        self,
        cfg: RunConfig,
        sm: SeedManager,
        truth: LatentTruth,
        *,
        effort: int | None = None,
        max_passes: int | None = None,
    ) -> PlatformPlan:
        cfg_ugv = self._prepared_cfg(cfg)
        if effort is not None:
            cfg_ugv = cfg_ugv.model_copy(update={"n_waypoints": max(1, int(effort))})
        env = truth.environment
        support = truth.ecological_support

        # A dedicated namespace: the legacy pipeline requested the *landscape*
        # stream a second time here, which replays the canopy-synthesis draws
        # and correlates obstacle placement with the canopy field.
        trav_cfg = cfg.environment.traversability_params or TraversabilityCfg()
        graph = build_traversability_graph(env, trav_cfg, sm.stream("truth/traversability"))

        layout = _candidate_layout(cfg_ugv, support, env)

        # Corrective plan section 4.8: the configured policy is now consulted,
        # over graph cost. The legacy pipeline carried `route_policy` only into
        # provenance and always drove a greedy nearest-neighbour tour.
        policy = route_policy_for(
            cfg_ugv.route_policy, env, layout.x_m, layout.y_m
        )
        routing_gen = sm.stream("platform/ugv/routing")

        chunks: list[UGVMission] = []
        remaining = list(range(layout.n_sites))
        try:
            while remaining and len(chunks) < cfg_ugv.max_sorties:
                mission = plan_mission(
                    cfg_ugv,
                    env,
                    graph,
                    _sublayout(layout, remaining),
                    policy=policy,
                    gen=routing_gen,
                )
                if not mission.visited:
                    break
                chunks.append(mission)
                covered = {int(wp.site_id) for wp in mission.visited}
                remaining = [
                    i for i in remaining if int(layout.site_id[i]) not in covered
                ]
        except UGVBaseUnplaceableError as exc:
            return PlatformPlan(
                intervals=empty_intervals("ugv", [cfg_ugv.sensor]),
                operational={
                    "n_sorties": 0.0,
                    "n_passes": 0.0,
                    "waypoints_visited": 0.0,
                    **_realized_params(cfg_ugv),
                },
                infeasible_reason=f"UGV base could not be placed: {exc}",
            )

        sorties_per_pass = len(chunks)
        if sorties_per_pass == 0:
            return PlatformPlan(
                intervals=empty_intervals("ugv", [cfg_ugv.sensor]),
                operational={
                    "n_sorties": 0.0,
                    "n_passes": 0.0,
                    "waypoints_visited": 0.0,
                    **_realized_params(cfg_ugv),
                },
                infeasible_reason="no candidate site is reachable on the traversability graph",
            )

        pass_active_s = sum(
            m.log.travel_time_s + m.log.settling_time_s + m.log.recording_time_s
            for m in chunks
        )
        pass_span_s = pass_active_s + (sorties_per_pass - 1) * cfg_ugv.turnaround_time_s
        n_passes = n_sorties_in_window(
            pass_span_s,
            cfg_ugv.turnaround_time_s,
            cfg.simulation.duration_s,
            max_sorties=max(1, cfg_ugv.max_sorties // sorties_per_pass),
        )
        if max_passes is not None:
            n_passes = min(n_passes, max(1, int(max_passes)))

        pass_start_times_s = [
            p * (pass_span_s + float(cfg_ugv.turnaround_time_s)) for p in range(n_passes)
        ]
        passes = [chunks for _ in range(n_passes)]

        intervals = ugv_intervals(
            cfg_ugv,
            passes,
            pass_start_times_s,
            support,
            duration_s=float(cfg.simulation.duration_s),
            masking=cfg.disturbance.enabled and cfg.disturbance.masking,
            approach_radius_m=_approach_radius_m(cfg),
        )

        n_visited = sum(len(m.visited) for m in chunks)
        return PlatformPlan(
            intervals=intervals,
            operational={
                "n_sorties": float(sorties_per_pass * n_passes),
                "sorties_per_pass": float(sorties_per_pass),
                "n_passes": float(n_passes),
                "n_occasions": float(n_passes),
                "waypoints_visited": float(n_visited),
                "waypoints_planned": float(layout.n_sites),
                "waypoints_inaccessible": float(
                    sum(m.log.waypoints_inaccessible for m in chunks)
                ),
                "distance_m": float(sum(m.log.distance_m for m in chunks) * n_passes),
                "travel_time_s": float(sum(m.log.travel_time_s for m in chunks) * n_passes),
                "settling_time_s": float(
                    sum(m.log.settling_time_s for m in chunks) * n_passes
                ),
                "energy_wh": float(sum(m.log.energy_wh for m in chunks) * n_passes),
                "effective_speed_ms": float(chunks[0].log.effective_speed_ms),
                "sensor_quality": float(chunks[0].sensor_quality_db),
                "returned_to_base": float(all(m.log.returned_to_base for m in chunks)),
                **_realized_params(cfg_ugv),
            },
        )

    def disturb(
        self,
        cfg: RunConfig,
        sm: SeedManager,
        truth: LatentTruth,
        intervals: ReceiverIntervals,
    ) -> tuple[CallSet, np.ndarray]:
        from forest_acoustics.simulation.adapters.disturbance import apply_platform_disturbance

        if not (cfg.disturbance.enabled and cfg.disturbance.behavioral_suppression):
            return undisturbed(truth)
        return apply_platform_disturbance(
            cfg, truth, intervals, sm.stream("platform/ugv/disturbance")
        )


def _candidate_layout(
    cfg_ugv: UGVCfg, support: EcologicalSupport, env: Environment
) -> StationLayout:
    """Select ``n_waypoints`` support cells as UGV targets.

    Targets are support cells; the graph-snapped realized recording position is
    resolved later by :func:`plan_mission` and preserved separately on the
    intervals, so target and receiver coordinates never collapse into one.
    """
    n = min(int(cfg_ugv.n_waypoints), support.n_sites)
    if n <= 0:
        n = 1
    chosen = np.unique(np.linspace(0, support.n_sites - 1, num=n).round().astype(np.int64))
    x_m = support.x_m[chosen]
    y_m = support.y_m[chosen]
    ground = np.asarray(env.ground_elevation_m_at(x_m, y_m), dtype=np.float64)
    return StationLayout(
        site_id=support.site_id[chosen],
        x_m=np.ascontiguousarray(x_m),
        y_m=np.ascontiguousarray(y_m),
        z_m=ground + float(cfg_ugv.mast_height_m),
        habitat_covariate=support.habitat_covariate[chosen],
    )


def _sublayout(layout: StationLayout, indices: list[int]) -> StationLayout:
    idx = np.asarray(indices, dtype=np.int64)
    return StationLayout(
        site_id=layout.site_id[idx],
        x_m=layout.x_m[idx],
        y_m=layout.y_m[idx],
        z_m=layout.z_m[idx],
        habitat_covariate=layout.habitat_covariate[idx],
    )

"""UAV adapter for the corrected survey pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.config.models import UAVCfg
from forest_acoustics.platforms.budget import prepare_platform_cfg
from forest_acoustics.platforms.uav import UAVMission, plan_mission
from forest_acoustics.simulation.receivers import uav_intervals
from forest_acoustics.simulation.records import Route, StationLayout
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

__all__ = ["UAVAdapter"]


def _realized_params(cfg_uav: UAVCfg) -> dict[str, float]:
    """The swept UAV parameters, as actually applied to this mission.

    Sensitivity sweeps set these through ``platforms.uav.overrides``, and the
    programme has to be able to show that the requested value reached the
    observation model rather than trusting that it did. ``recording`` is the
    mode-dependent self-noise that actually sets the recording noise floor;
    the per-mode values are reported alongside it because the noise offset is
    applied to all three.
    """
    recording_db = (
        cfg_uav.self_noise_landed_db
        if cfg_uav.recording_mode == "landed"
        else cfg_uav.self_noise_hover_db
    )
    return {
        "realized_dwell_s": float(cfg_uav.dwell_s),
        "realized_self_noise_hover_db": float(cfg_uav.self_noise_hover_db),
        "realized_self_noise_transit_db": float(cfg_uav.self_noise_transit_db),
        "realized_self_noise_landed_db": float(cfg_uav.self_noise_landed_db),
        "realized_self_noise_recording_db": float(recording_db),
        "realized_sensor_self_noise_db": float(cfg_uav.sensor.self_noise_db),
    }


class UAVAdapter:
    """Fast, short-endurance flights repeating coverage passes over the window."""

    platform = "uav"
    #: Each pass is a fresh chain of sorties to launch, supervise and recover.
    pass_budget_lever = True

    def _prepared_cfg(self, cfg: RunConfig) -> UAVCfg:
        if cfg.platforms.uav.config is None:
            raise ValueError("the uav platform requires platforms.uav.config to be set")
        return prepare_platform_cfg("uav", UAVCfg.from_yaml(cfg.platforms.uav.config), cfg)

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
        cfg_uav = self._prepared_cfg(cfg)
        if effort is not None:
            cfg_uav = cfg_uav.model_copy(update={"n_waypoints": max(1, int(effort))})
        env = truth.environment
        support = truth.ecological_support

        layout = _candidate_layout(cfg_uav, support, env)
        base_x_m, base_y_m = float(env.grid.width_m) / 2.0, float(env.grid.height_m) / 2.0

        policy = route_policy_for(
            cfg_uav.route_policy, env, layout.x_m, layout.y_m
        )
        order = policy.order(
            layout.x_m, layout.y_m, base_x_m, base_y_m, sm.stream("platform/uav/routing")
        )
        route = _route_from(layout, order, cfg_uav, base_x_m, base_y_m)

        # One coverage pass is the chain of battery-limited sorties needed to
        # reach every candidate once; passes then repeat to fill the calendar,
        # so K = n_passes.
        chunks: list[UAVMission] = []
        remaining = list(range(len(route.site_id)))
        while remaining and len(chunks) < cfg_uav.max_sorties:
            mission = plan_mission(cfg_uav, env, _subroute(route, remaining))
            if not mission.visited:
                break
            chunks.append(mission)
            covered = {int(wp.site_id) for wp in mission.visited}
            remaining = [i for i in remaining if int(route.site_id[i]) not in covered]

        sorties_per_pass = len(chunks)
        if sorties_per_pass == 0:
            return PlatformPlan(
                intervals=uav_intervals(
                    cfg_uav, [], [], support, duration_s=cfg.simulation.duration_s, masking=True
                ),
                operational={"n_sorties": 0.0, "n_passes": 0.0, **_realized_params(cfg_uav)},
                infeasible_reason="no candidate waypoint is within endurance range of base",
            )

        pass_active_s = sum(
            m.log.flight_time_s + m.log.recording_time_s for m in chunks
        )
        # Turnaround is charged *between* sorties, not after the last one
        # (corrective plan section 10.1); the legacy path charged one per sortie.
        pass_span_s = pass_active_s + (sorties_per_pass - 1) * cfg_uav.turnaround_time_s
        n_passes = n_sorties_in_window(
            pass_span_s,
            cfg_uav.turnaround_time_s,
            cfg.simulation.duration_s,
            launch_offset_s=cfg_uav.launch_time_s,
            max_sorties=max(1, cfg_uav.max_sorties // sorties_per_pass),
        )
        if max_passes is not None:
            n_passes = min(n_passes, max(1, int(max_passes)))

        pass_start_times_s = [
            float(cfg_uav.launch_time_s)
            + p * (pass_span_s + float(cfg_uav.turnaround_time_s))
            for p in range(n_passes)
        ]
        passes = [chunks for _ in range(n_passes)]

        intervals = uav_intervals(
            cfg_uav,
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
                "waypoints_planned": float(len(route.site_id)),
                "distance_m": float(sum(m.log.distance_m for m in chunks) * n_passes),
                "flight_time_s": float(sum(m.log.flight_time_s for m in chunks) * n_passes),
                "energy_wh": float(sum(m.log.energy_wh for m in chunks) * n_passes),
                "returned_to_base": float(all(m.log.returned_to_base for m in chunks)),
                **_realized_params(cfg_uav),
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
            cfg, truth, intervals, sm.stream("platform/uav/disturbance")
        )


def _candidate_layout(
    cfg_uav: UAVCfg, support: EcologicalSupport, env: Environment
) -> StationLayout:
    """Select ``n_waypoints`` support cells, evenly strided over the support.

    Candidates are support cells rather than a private lattice, so the UAV's
    targets are drawn from the same landscape units as every other platform.
    """
    n = min(int(cfg_uav.n_waypoints), support.n_sites)
    if n <= 0:
        n = 1
    chosen = np.linspace(0, support.n_sites - 1, num=n).round().astype(np.int64)
    chosen = np.unique(chosen)

    x_m = support.x_m[chosen]
    y_m = support.y_m[chosen]
    from forest_acoustics.platforms.uav import recording_position

    positions = [
        recording_position(env, float(x), float(y), cfg_uav, "hover")
        for x, y in zip(x_m, y_m, strict=True)
    ]
    return StationLayout(
        site_id=support.site_id[chosen],
        x_m=np.array([p[0] for p in positions], dtype=np.float64),
        y_m=np.array([p[1] for p in positions], dtype=np.float64),
        z_m=np.array([p[2] for p in positions], dtype=np.float64),
        habitat_covariate=support.habitat_covariate[chosen],
    )


def _route_from(
    layout: StationLayout, order: np.ndarray, cfg_uav: UAVCfg, base_x_m: float, base_y_m: float
) -> Route:
    mode = "landed" if cfg_uav.recording_mode == "landed" else "hover"
    return Route(
        site_id=layout.site_id[order],
        x_m=layout.x_m[order],
        y_m=layout.y_m[order],
        z_m=layout.z_m[order],
        mode=np.array([mode] * len(order), dtype=object),
        base_x_m=base_x_m,
        base_y_m=base_y_m,
    )


def _subroute(route: Route, indices: list[int]) -> Route:
    idx = np.asarray(indices, dtype=np.int64)
    return Route(
        site_id=route.site_id[idx],
        x_m=route.x_m[idx],
        y_m=route.y_m[idx],
        z_m=route.z_m[idx],
        mode=route.mode[idx],
        base_x_m=route.base_x_m,
        base_y_m=route.base_y_m,
    )

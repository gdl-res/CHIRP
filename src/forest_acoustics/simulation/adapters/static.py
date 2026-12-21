"""Static-station adapter for the corrected survey pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.config.models import StaticStationCfg
from forest_acoustics.platforms.budget import prepare_platform_cfg
from forest_acoustics.platforms.static import StaticNetwork
from forest_acoustics.simulation.receivers import static_intervals

from .base import PlatformPlan, undisturbed

if TYPE_CHECKING:
    from forest_acoustics.config.models import RunConfig
    from forest_acoustics.simulation.records import CallSet, ReceiverIntervals
    from forest_acoustics.simulation.seeds import SeedManager
    from forest_acoustics.simulation.truth import LatentTruth

__all__ = ["StaticAdapter"]


class StaticAdapter:
    """Fixed stations recording on a schedule; no routing, no transit."""

    platform = "static"
    #: Stations stay deployed for the whole window regardless of how many
    #: occasions the schedule defines, so occasions return no budget.
    pass_budget_lever = False

    def _prepared_cfg(self, cfg: RunConfig) -> StaticStationCfg:
        if cfg.platforms.static.config is None:
            raise ValueError("the static platform requires platforms.static.config to be set")
        return prepare_platform_cfg(
            "static", StaticStationCfg.from_yaml(cfg.platforms.static.config), cfg
        )

    def native_effort(self, cfg: RunConfig) -> int:
        return int(self._prepared_cfg(cfg).n_stations)

    def plan(
        self,
        cfg: RunConfig,
        sm: SeedManager,
        truth: LatentTruth,
        *,
        effort: int | None = None,
        max_passes: int | None = None,
    ) -> PlatformPlan:
        del max_passes  # not a budget lever for static; see `pass_budget_lever`
        static_cfg = self._prepared_cfg(cfg)
        if effort is not None:
            static_cfg = static_cfg.model_copy(update={"n_stations": max(1, int(effort))})
        network = StaticNetwork.build(
            static_cfg, truth.environment, sm, cfg.simulation.duration_s
        )

        active_until = _attrition_times_s(static_cfg, network, cfg, sm)
        intervals = static_intervals(
            network,
            truth.ecological_support,
            duration_s=float(cfg.simulation.duration_s),
            station_active_until_s=active_until,
        )

        stations_lost = (
            float(np.count_nonzero(active_until < cfg.simulation.duration_s))
            if active_until is not None
            else 0.0
        )
        return PlatformPlan(
            intervals=intervals,
            operational={
                "n_stations": float(network.layout.n_sites),
                "n_occasions": float(network.schedule.n_occasions),
                "stations_lost": stations_lost,
                "distance_m": 0.0,
                "travel_time_s": 0.0,
                "n_sorties": 0.0,
                "n_passes": float(network.schedule.n_occasions),
                # The swept station-network parameters, as actually applied.
                # `n_stations` above is the realized count after any budget
                # cap; these record what the network was configured with, so a
                # sweep can be shown to have reached the observation model.
                "realized_n_stations": float(static_cfg.n_stations),
                "realized_occasions": float(static_cfg.occasions),
                "realized_occasion_length_s": float(static_cfg.occasion_length_s),
                "realized_duty_cycle": float(static_cfg.duty_cycle),
                "realized_attrition_rate_per_day": float(static_cfg.attrition_rate_per_day),
                "realized_sensor_self_noise_db": float(static_cfg.sensor.self_noise_db),
                # The station's microphone array. Reported for the same reason
                # the UGV's is: when microphone count is the swept parameter,
                # a sweep that failed to reach the observation model is
                # indistinguishable from one with no effect.
                "realized_sensor_array_size": float(static_cfg.sensor.array_size),
                "realized_sensor_array_gain_db": float(
                    static_cfg.sensor.array_gain_db if static_cfg.sensor.array_size > 1 else 0.0
                ),
            },
        )

    def disturb(
        self,
        cfg: RunConfig,
        sm: SeedManager,
        truth: LatentTruth,
        intervals: ReceiverIntervals,
    ) -> tuple[CallSet, np.ndarray]:
        """Static stations do not disturb during the survey.

        Deployment disturbance is a one-time event before recording begins and
        is carried as an amplitude only (``StaticNetwork.deploy_disturbance_db``);
        modelling its behavioral effect is WP3 work. Returning the identity here
        is therefore the legacy-faithful behavior, not an oversight.
        """
        return undisturbed(truth)


def _attrition_times_s(
    static_cfg: StaticStationCfg,
    network: StaticNetwork,
    cfg: RunConfig,
    sm: SeedManager,
) -> np.ndarray | None:
    """Per-station loss time from attrition, or ``None`` when disabled."""
    rate_per_day = float(static_cfg.attrition_rate_per_day)
    if rate_per_day <= 0.0:
        return None
    gen = sm.stream("platform/static/attrition")
    rate_per_s = rate_per_day / 86400.0
    return np.asarray(gen.exponential(1.0 / rate_per_s, size=network.layout.n_sites))

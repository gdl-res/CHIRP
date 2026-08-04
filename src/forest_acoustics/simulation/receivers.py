"""Build :class:`ReceiverIntervals` for each platform (corrective plan section 7.2).

Every platform's sampling design reduces to the same primitive -- a receiver at
a position, live over a time window, with a sensor and a self-noise level -- so
the corrected observation model needs only one matcher rather than three
per-platform detection loops.

These emitters live here rather than in the platform modules so that the legacy
survey pipelines (which the corrective plan freezes for reproducibility) are not
touched at all. They read the platform modules' existing mission and schedule
records; they do not re-derive any timing.

Presence versus recording
-------------------------
Intervals carry ``is_recording``. A UGV settling with its motors off is present
and disturbing animals but not yet listening, so it is emitted as a
presence-only interval: the disturbance model consumes it, the matcher (which
takes ``intervals.recording``) does not. That is the hook the corrected
disturbance model in WP3 attaches to, and it is why approach and settling can be
real timeline segments rather than a shifted timestamp.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from forest_acoustics.simulation.records import ReceiverIntervals

if TYPE_CHECKING:
    from forest_acoustics.config.models import SensorCfg, UAVCfg, UGVCfg
    from forest_acoustics.platforms.base import RecordingSchedule
    from forest_acoustics.platforms.static import StaticNetwork
    from forest_acoustics.platforms.uav import UAVMission
    from forest_acoustics.platforms.ugv import UGVMission
    from forest_acoustics.simulation.records import EcologicalSupport

__all__ = [
    "concat_intervals",
    "empty_intervals",
    "static_intervals",
    "uav_intervals",
    "ugv_intervals",
]

_SILENT_DB = float("-inf")


def empty_intervals(platform: str, sensors: list[SensorCfg]) -> ReceiverIntervals:
    """A zero-row interval set, for a platform that never deployed."""
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    return ReceiverIntervals(
        receiver_id=empty_i,
        interval_id=empty_i.copy(),
        platform=platform,
        receiver_target_site_id=empty_i.copy(),
        x_m=empty_f,
        y_m=empty_f.copy(),
        z_m=empty_f.copy(),
        active_start_s=empty_f.copy(),
        active_end_s=empty_f.copy(),
        occasion_index=empty_i.copy(),
        sensor_index=empty_i.copy(),
        sensors=list(sensors),
        platform_mode=np.empty(0, dtype=object),
        platform_noise_db=empty_f.copy(),
        sensor_gain_db=empty_f.copy(),
        is_recording=np.empty(0, dtype=bool),
    )


def _build(
    platform: str,
    sensors: list[SensorCfg],
    rows: list[dict[str, float | int | str | bool]],
) -> ReceiverIntervals:
    """Assemble accumulated row dicts into a structure-of-arrays record."""
    if not rows:
        return empty_intervals(platform, sensors)

    def col(name: str, dtype: type) -> np.ndarray:
        return np.array([r[name] for r in rows], dtype=dtype)

    return ReceiverIntervals(
        receiver_id=col("receiver_id", np.int64),
        interval_id=np.arange(len(rows), dtype=np.int64),
        platform=platform,
        receiver_target_site_id=col("receiver_target_site_id", np.int64),
        x_m=col("x_m", np.float64),
        y_m=col("y_m", np.float64),
        z_m=col("z_m", np.float64),
        active_start_s=col("active_start_s", np.float64),
        active_end_s=col("active_end_s", np.float64),
        occasion_index=col("occasion_index", np.int64),
        sensor_index=col("sensor_index", np.int64),
        sensors=list(sensors),
        platform_mode=np.array([r["platform_mode"] for r in rows], dtype=object),
        platform_noise_db=col("platform_noise_db", np.float64),
        sensor_gain_db=col("sensor_gain_db", np.float64),
        is_recording=col("is_recording", bool),
    )


def concat_intervals(*sets: ReceiverIntervals) -> ReceiverIntervals:
    """Concatenate interval sets, renumbering ``interval_id`` contiguously."""
    present = [s for s in sets if len(s)]
    if not present:
        return sets[0] if sets else empty_intervals("none", [])
    if len({s.platform for s in present}) != 1:
        raise ValueError("cannot concatenate intervals from different platforms")

    sensors = list(present[0].sensors)
    offsets = np.cumsum([0] + [len(s.sensors) for s in present[:-1]])
    for extra in present[1:]:
        sensors.extend(extra.sensors)

    def cat(name: str) -> np.ndarray:
        return np.concatenate([getattr(s, name) for s in present])

    sensor_index = np.concatenate(
        [s.sensor_index + int(off) for s, off in zip(present, offsets, strict=True)]
    )
    total = sum(len(s) for s in present)
    return ReceiverIntervals(
        receiver_id=cat("receiver_id"),
        interval_id=np.arange(total, dtype=np.int64),
        platform=present[0].platform,
        receiver_target_site_id=cat("receiver_target_site_id"),
        x_m=cat("x_m"),
        y_m=cat("y_m"),
        z_m=cat("z_m"),
        active_start_s=cat("active_start_s"),
        active_end_s=cat("active_end_s"),
        occasion_index=cat("occasion_index"),
        sensor_index=sensor_index,
        sensors=sensors,
        platform_mode=cat("platform_mode"),
        platform_noise_db=cat("platform_noise_db"),
        sensor_gain_db=cat("sensor_gain_db"),
        is_recording=cat("is_recording"),
    )


def static_intervals(
    network: StaticNetwork,
    support: EcologicalSupport,
    *,
    duration_s: float,
    station_active_until_s: np.ndarray | None = None,
) -> ReceiverIntervals:
    """One interval per (station, occasion).

    Two deliberate differences from the legacy static pipeline:

    - **``duty_cycle`` gates the searchable window.** On the legacy path it
      affects only the recording-time tally
      (:meth:`RecordingSchedule.total_recording_time_s`) while detection scans
      the whole occasion; a station recording half of an occasion cannot hear
      the other half.
    - **The survey window is enforced.** Occasions are clipped to
      ``duration_s``, so a schedule whose final occasion overhangs the calendar
      cannot contribute unobservable recording time.

    Args:
        network: the placed static network.
        support: the shared ecological support, for cell attribution.
        duration_s: the survey window; intervals are clipped to it.
        station_active_until_s: per-station loss time from attrition, or
            ``None`` when no station is lost. Occasions starting after a
            station's loss are dropped -- an inactive receiver simply has no
            interval.
    """
    schedule: RecordingSchedule = network.schedule
    layout = network.layout
    cell = support.site_index_at(layout.x_m, layout.y_m)
    window_s = float(schedule.occasion_length_s) * float(schedule.duty_cycle)

    rows: list[dict[str, float | int | str | bool]] = []
    for k in range(schedule.n_occasions):
        start = float(schedule.occasion_start_s[k])
        end = min(start + window_s, float(duration_s))
        if end <= start:
            continue
        for j in range(layout.n_sites):
            if station_active_until_s is not None and start >= float(
                station_active_until_s[j]
            ):
                continue
            rows.append(
                {
                    "receiver_id": j,
                    "receiver_target_site_id": int(cell[j]),
                    "x_m": float(layout.x_m[j]),
                    "y_m": float(layout.y_m[j]),
                    "z_m": float(layout.z_m[j]),
                    "active_start_s": start,
                    "active_end_s": end,
                    "occasion_index": k,
                    "sensor_index": 0,
                    "platform_mode": "static",
                    "platform_noise_db": _SILENT_DB,
                    "sensor_gain_db": 0.0,
                    "is_recording": True,
                }
            )
    return _build("static", [network.sensor], rows)


def approach_duration_s(approach_radius_m: float, speed_ms: float) -> float:
    """How long a platform spends inside its approach radius before arriving.

    ``approach_radius_m / speed_ms``. Both directions the corrective plan
    requires follow from this being an *interval* rather than a shifted onset:
    a wider radius and a slower approach both lengthen it, so both can only
    increase accumulated exposure.
    """
    if speed_ms <= 0.0 or approach_radius_m <= 0.0:
        return 0.0
    return float(approach_radius_m) / float(speed_ms)


def uav_intervals(
    cfg_uav: UAVCfg,
    passes: list[list[UAVMission]],
    pass_start_times_s: list[float],
    support: EcologicalSupport,
    *,
    duration_s: float,
    masking: bool,
    approach_radius_m: float | None = None,
) -> ReceiverIntervals:
    """One interval per (visited waypoint, pass).

    Uses each mission's recorded :attr:`UAVMission.arrival_times_s` rather than
    replaying the mission timing model downstream.

    Args:
        cfg_uav: the UAV configuration, for dwell, turnaround and self-noise.
        passes: per coverage pass, the chain of battery-limited missions.
        pass_start_times_s: absolute start time of each pass.
        support: the shared ecological support.
        duration_s: the survey window; intervals beyond it are dropped.
        masking: when ``False``, platform self-noise is silenced so that
            behavioral disturbance can be studied without acoustic masking.
    """
    from forest_acoustics.platforms.uav import self_noise_db

    rows: list[dict[str, float | int | str | bool]] = []
    for pass_index, (chunks, pass_start_s) in enumerate(
        zip(passes, pass_start_times_s, strict=True)
    ):
        clock_s = float(pass_start_s)
        for mission in chunks:
            for waypoint, arrival_s in zip(
                mission.visited, mission.arrival_times_s, strict=True
            ):
                start = clock_s + float(arrival_s)
                end = start + float(cfg_uav.dwell_s)
                if start >= duration_s:
                    continue
                mode = str(waypoint.mode)
                cell = int(
                    support.site_index_at(
                        np.array([waypoint.x_m]), np.array([waypoint.y_m])
                    )[0]
                )
                common = {
                    "receiver_id": int(waypoint.site_id),
                    "receiver_target_site_id": cell,
                    "x_m": float(waypoint.x_m),
                    "y_m": float(waypoint.y_m),
                    "z_m": float(waypoint.z_m),
                    "occasion_index": pass_index,
                    "sensor_index": 0,
                    "sensor_gain_db": 0.0,
                }
                approach_s = approach_duration_s(
                    approach_radius_m or 0.0, float(cfg_uav.cruise_speed_ms)
                )
                if approach_s > 0.0:
                    rows.append(
                        {
                            **common,
                            "active_start_s": max(start - approach_s, 0.0),
                            "active_end_s": start,
                            "platform_mode": "transit",
                            "platform_noise_db": (
                                self_noise_db(cfg_uav, "transit") if masking else _SILENT_DB
                            ),
                            "is_recording": False,
                        }
                    )
                rows.append(
                    {
                        **common,
                        "active_start_s": start,
                        "active_end_s": min(end, float(duration_s)),
                        "platform_mode": mode,
                        "platform_noise_db": (
                            self_noise_db(cfg_uav, mode) if masking else _SILENT_DB
                        ),
                        "is_recording": True,
                    }
                )
            clock_s += (
                mission.log.flight_time_s
                + mission.log.recording_time_s
                + cfg_uav.turnaround_time_s
            )
    return _build("uav", [cfg_uav.sensor], rows)


def ugv_intervals(
    cfg_ugv: UGVCfg,
    passes: list[list[UGVMission]],
    pass_start_times_s: list[float],
    support: EcologicalSupport,
    *,
    duration_s: float,
    masking: bool,
    include_settling: bool = True,
    approach_radius_m: float | None = None,
) -> ReceiverIntervals:
    """One recording interval per (visited waypoint, pass), plus settling presence.

    Settling is emitted as a presence-only interval (``is_recording=False``): the
    UGV has arrived and is disturbing nearby animals, but the microphone is not
    yet contributing detections.

    Both the *target* support cell and the graph-snapped realized recording
    position are preserved, per corrective plan section 6.1 -- the legacy path
    used the snapped position for acoustics but the candidate cell for truth.
    """
    from forest_acoustics.platforms.ugv import self_noise_db

    sensors: list[SensorCfg] = []
    sensor_slot: dict[int, int] = {}
    rows: list[dict[str, float | int | str | bool]] = []

    for pass_index, (chunks, pass_start_s) in enumerate(
        zip(passes, pass_start_times_s, strict=True)
    ):
        clock_s = float(pass_start_s)
        for mission in chunks:
            key = id(mission.sensor)
            if key not in sensor_slot:
                sensor_slot[key] = len(sensors)
                sensors.append(mission.sensor)
            slot = sensor_slot[key]

            for waypoint, arrival_s in zip(
                mission.visited, mission.arrival_times_s, strict=True
            ):
                arrive = clock_s + float(arrival_s)
                record_start = arrive + float(cfg_ugv.settling_time_s)
                record_end = record_start + float(cfg_ugv.dwell_s)
                if arrive >= duration_s:
                    continue
                cell = int(
                    support.site_index_at(
                        np.array([waypoint.x_m]), np.array([waypoint.y_m])
                    )[0]
                )
                common = {
                    "receiver_id": int(waypoint.site_id),
                    "receiver_target_site_id": cell,
                    "x_m": float(waypoint.x_m),
                    "y_m": float(waypoint.y_m),
                    "z_m": float(waypoint.z_m),
                    "occasion_index": pass_index,
                    "sensor_index": slot,
                    "sensor_gain_db": float(mission.sensor_quality_db),
                }
                approach_s = approach_duration_s(
                    approach_radius_m or 0.0, float(mission.log.effective_speed_ms)
                )
                if approach_s > 0.0:
                    rows.append(
                        {
                            **common,
                            "active_start_s": max(arrive - approach_s, 0.0),
                            "active_end_s": arrive,
                            "platform_mode": "transit",
                            "platform_noise_db": (
                                self_noise_db(cfg_ugv, "transit") if masking else _SILENT_DB
                            ),
                            "is_recording": False,
                        }
                    )
                if include_settling and cfg_ugv.settling_time_s > 0.0:
                    rows.append(
                        {
                            **common,
                            "active_start_s": arrive,
                            "active_end_s": min(record_start, float(duration_s)),
                            "platform_mode": "settling",
                            "platform_noise_db": (
                                self_noise_db(cfg_ugv, "settling") if masking else _SILENT_DB
                            ),
                            "is_recording": False,
                        }
                    )
                if record_start < duration_s:
                    rows.append(
                        {
                            **common,
                            "active_start_s": record_start,
                            "active_end_s": min(record_end, float(duration_s)),
                            "platform_mode": "recording",
                            "platform_noise_db": (
                                self_noise_db(cfg_ugv, "recording") if masking else _SILENT_DB
                            ),
                            "is_recording": True,
                        }
                    )
            clock_s += (
                mission.log.travel_time_s
                + mission.log.settling_time_s
                + mission.log.recording_time_s
                + cfg_ugv.turnaround_time_s
            )

    return _build("ugv", sensors or [cfg_ugv.sensor], rows)

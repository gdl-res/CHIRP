"""Shared domain-record dataclasses for the Milestone 2 static-station pipeline.

These are plain data containers (no simulation logic) shared as contracts
between the ecological-source, acoustics, sensor, and inference modules:

- :class:`SourcePopulation` -- per-caller (per-individual/territory) records
  produced by the occupancy/abundance/vertical-distribution models.
- :class:`CallSet` -- per-call-event records produced by the calling process,
  aligned one row per emitted call.
- :class:`DetectionResult` -- per-call acoustic-detection outcomes, aligned
  1:1 with a :class:`CallSet`.
- :class:`StationLayout` -- static-station site placements.
- :class:`DetectionHistory` -- the aggregated species x site x occasion
  detection array consumed by the ecological-inference layer.

All arrays are plain :mod:`numpy` arrays. Unit suffixes on field names follow
the project-wide SI convention (see ``CLAUDE.md``): ``_s`` seconds, ``_m``
meters, ``_hz`` hertz, ``_db`` decibels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SiteSupport(Protocol):
    """Anything that supplies indexed sites to the ecological source models.

    Structural, not nominal: both :class:`StationLayout` (the legacy path,
    where truth is drawn over a platform's own receiver placements) and
    :class:`EcologicalSupport` (the corrected path, where truth is drawn over a
    platform-independent tessellation) satisfy it, so
    :func:`~forest_acoustics.ecology.source.place_sources` serves both without
    a compatibility shim.
    """

    # Declared read-only so that both a mutable dataclass (`StationLayout`) and
    # a frozen one (`EcologicalSupport`) satisfy the protocol.
    @property
    def site_id(self) -> np.ndarray: ...

    @property
    def x_m(self) -> np.ndarray: ...

    @property
    def y_m(self) -> np.ndarray: ...

    @property
    def n_sites(self) -> int: ...


def _check_equal_length(lengths: dict[str, int]) -> None:
    """Raise ``ValueError`` if not all `lengths.values()` are equal."""
    values = list(lengths.values())
    if values and any(v != values[0] for v in values):
        raise ValueError(f"array length mismatch across fields: {lengths}")


@dataclass
class CallSet:
    """A batch of individual call (acoustic-event) records.

    Every field except ``species_ids`` is a 1-D :class:`numpy.ndarray` of
    length ``N`` (the number of calls); index ``i`` across all arrays refers
    to the same call.

    Attributes
    ----------
    species_index:
        Integer index into ``species_ids`` identifying each call's guild.
    source_id:
        Integer identifier of the emitting source (caller/individual).
    t_s:
        Emission time, seconds since the start of the simulation.
    x_m, y_m, z_m:
        Emission position; ``z_m`` is height above local ground.
    level_db:
        Source level of the call.
    center_frequency_hz:
        Center frequency of the call.
    bandwidth_hz:
        Call bandwidth.
    duration_s:
        Call duration.
    species_ids:
        Ordered list of guild identifiers; ``species_index`` values index
        into this list.
    """

    species_index: np.ndarray
    source_id: np.ndarray
    t_s: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    level_db: np.ndarray
    center_frequency_hz: np.ndarray
    bandwidth_hz: np.ndarray
    duration_s: np.ndarray
    species_ids: list[str]

    def __post_init__(self) -> None:
        _check_equal_length(
            {
                "species_index": len(self.species_index),
                "source_id": len(self.source_id),
                "t_s": len(self.t_s),
                "x_m": len(self.x_m),
                "y_m": len(self.y_m),
                "z_m": len(self.z_m),
                "level_db": len(self.level_db),
                "center_frequency_hz": len(self.center_frequency_hz),
                "bandwidth_hz": len(self.bandwidth_hz),
                "duration_s": len(self.duration_s),
            }
        )

    def __len__(self) -> int:
        return len(self.t_s)

    @property
    def n_calls(self) -> int:
        """Number of call events in this set."""
        return len(self)

    @classmethod
    def empty(cls, species_ids: list[str]) -> CallSet:
        """Construct a zero-length :class:`CallSet` for the given guild list."""
        empty_int = np.empty(0, dtype=np.int64)
        empty_float = np.empty(0, dtype=np.float64)
        return cls(
            species_index=empty_int,
            source_id=empty_int.copy(),
            t_s=empty_float,
            x_m=empty_float.copy(),
            y_m=empty_float.copy(),
            z_m=empty_float.copy(),
            level_db=empty_float.copy(),
            center_frequency_hz=empty_float.copy(),
            bandwidth_hz=empty_float.copy(),
            duration_s=empty_float.copy(),
            species_ids=list(species_ids),
        )

    def select(self, mask: np.ndarray) -> CallSet:
        """Return a new :class:`CallSet` containing only rows where `mask` is True.

        `mask` may be a boolean array of length ``len(self)`` or an integer
        index array, matching :mod:`numpy` fancy-indexing semantics.
        """
        return CallSet(
            species_index=self.species_index[mask],
            source_id=self.source_id[mask],
            t_s=self.t_s[mask],
            x_m=self.x_m[mask],
            y_m=self.y_m[mask],
            z_m=self.z_m[mask],
            level_db=self.level_db[mask],
            center_frequency_hz=self.center_frequency_hz[mask],
            bandwidth_hz=self.bandwidth_hz[mask],
            duration_s=self.duration_s[mask],
            species_ids=self.species_ids,
        )


@dataclass
class SourcePopulation:
    """A batch of per-caller (per-individual/territory) source records.

    One row per latent source (e.g. a territorial individual), as opposed to
    :class:`CallSet` which has one row per emitted call. All array fields
    have equal length ``N`` (the number of sources).

    Attributes
    ----------
    species_index:
        Integer index into ``species_ids`` identifying each source's guild.
    source_id:
        Unique integer identifier for each source.
    site_id:
        Integer identifier of the site/cell each source is associated with.
    x_m, y_m, z_m:
        Source position; ``z_m`` is height above local ground.
    species_ids:
        Ordered list of guild identifiers.
    """

    species_index: np.ndarray
    source_id: np.ndarray
    site_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    species_ids: list[str]

    def __post_init__(self) -> None:
        _check_equal_length(
            {
                "species_index": len(self.species_index),
                "source_id": len(self.source_id),
                "site_id": len(self.site_id),
                "x_m": len(self.x_m),
                "y_m": len(self.y_m),
                "z_m": len(self.z_m),
            }
        )

    def __len__(self) -> int:
        return len(self.source_id)


@dataclass
class DetectionResult:
    """Per-call acoustic-detection outcomes, aligned 1:1 with a :class:`CallSet`.

    Every field is a 1-D array of length ``N``, where row ``i`` corresponds
    to row ``i`` of the :class:`CallSet` this result was computed from.

    Attributes
    ----------
    received_level_db:
        Received sound level at the sensor.
    noise_db:
        Total noise level at the sensor (ambient + platform self-noise,
        combined as acoustic power, not summed in dB).
    snr_db:
        ``received_level_db - noise_db``.
    p_detect:
        Probability of detection given ``snr_db`` (and call properties).
    detected:
        Boolean realization of a detection draw from ``p_detect``.
    """

    received_level_db: np.ndarray
    noise_db: np.ndarray
    snr_db: np.ndarray
    p_detect: np.ndarray
    detected: np.ndarray

    def __post_init__(self) -> None:
        _check_equal_length(
            {
                "received_level_db": len(self.received_level_db),
                "noise_db": len(self.noise_db),
                "snr_db": len(self.snr_db),
                "p_detect": len(self.p_detect),
                "detected": len(self.detected),
            }
        )

    def __len__(self) -> int:
        return len(self.detected)


@dataclass
class StationLayout:
    """Static-station site placements.

    Attributes
    ----------
    site_id:
        Integer identifier for each site.
    x_m, y_m:
        Ground-plane site position.
    z_m:
        Sensor mounting height above local ground at the site.
    habitat_covariate:
        Per-site scalar habitat covariate used by the occupancy model.
    """

    site_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    habitat_covariate: np.ndarray

    def __post_init__(self) -> None:
        _check_equal_length(
            {
                "site_id": len(self.site_id),
                "x_m": len(self.x_m),
                "y_m": len(self.y_m),
                "z_m": len(self.z_m),
                "habitat_covariate": len(self.habitat_covariate),
            }
        )

    def __len__(self) -> int:
        return len(self.site_id)

    @property
    def n_sites(self) -> int:
        """Number of sites in this layout."""
        return len(self)


#: Positions per batch in :meth:`EcologicalSupport.site_index_at`. Bounds peak
#: memory of the nearest-site search; the result is independent of its value.
_SITE_INDEX_CHUNK = 1 << 16


@dataclass(frozen=True)
class EcologicalSupport:
    """Platform-independent tessellation of the landscape into analysis units.

    This is the spatial domain of the latent ecological truth in the corrected
    model (``science_model_version: "v2"``): occupancy, abundance and source
    placement are drawn over these cells, and *every* platform in a comparison
    group observes the same realization over the same support.

    It is deliberately distinct from :class:`StationLayout`, which records where
    a particular platform put its receivers. Conflating the two is the legacy
    defect this type exists to remove: when truth is drawn over a platform's own
    layout, the platform configuration silently determines how many animals
    exist in the landscape.

    Attributes
    ----------
    site_id:
        Integer identifier of each support cell, ``0 .. n_sites - 1``.
    x_m, y_m:
        Cell-centre position in the ground plane.
    ground_z_m:
        Ground elevation at the cell centre.
    habitat_covariate:
        Per-cell scalar habitat covariate driving the occupancy model.
    canopy_height_m:
        Canopy height at the cell centre, bounding source heights.
    spacing_m:
        Lattice pitch used to build the support.
    """

    site_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    ground_z_m: np.ndarray
    habitat_covariate: np.ndarray
    canopy_height_m: np.ndarray
    spacing_m: float

    def __post_init__(self) -> None:
        _check_equal_length(
            {
                "site_id": len(self.site_id),
                "x_m": len(self.x_m),
                "y_m": len(self.y_m),
                "ground_z_m": len(self.ground_z_m),
                "habitat_covariate": len(self.habitat_covariate),
                "canopy_height_m": len(self.canopy_height_m),
            }
        )
        # A frozen dataclass protects the field bindings; marking the arrays
        # read-only protects their contents, so a platform cannot mutate the
        # shared truth it was handed.
        for field_name in (
            "site_id",
            "x_m",
            "y_m",
            "ground_z_m",
            "habitat_covariate",
            "canopy_height_m",
        ):
            getattr(self, field_name).setflags(write=False)

    def __len__(self) -> int:
        return len(self.site_id)

    @property
    def n_sites(self) -> int:
        """Number of support cells."""
        return len(self)

    def site_index_at(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """Return the index of the nearest support cell to each position.

        Used to attribute a source, a call, or a receiver to a support cell.
        Positions outside the support extent map to the nearest edge cell
        rather than raising, so a receiver snapped onto a traversability graph
        just outside the lattice still resolves.
        """
        x = np.atleast_1d(np.asarray(x_m, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y_m, dtype=np.float64))
        # Chunked over positions: the dense (positions x sites) distance matrix
        # is 21 GiB for a 30-day, 2 km survey (7.2M calls x 400 support cells),
        # which is enough to end the run. Chunking bounds it at
        # `_SITE_INDEX_CHUNK x n_sites` without changing the result -- argmin
        # still sees every site for each position, and still breaks ties toward
        # the lowest site index.
        out = np.empty(x.shape[0], dtype=np.int64)
        for start in range(0, x.shape[0], _SITE_INDEX_CHUNK):
            stop = start + _SITE_INDEX_CHUNK
            dx = x[start:stop, None] - self.x_m[None, :]
            dy = y[start:stop, None] - self.y_m[None, :]
            out[start:stop] = np.argmin(dx * dx + dy * dy, axis=1)
        return out


@dataclass(frozen=True)
class ReceiverIntervals:
    """Every (receiver, active time window) a platform realizes during a survey.

    The corrected model's unifying observation primitive: a static station's
    scheduled occasion, a UAV's hover or landed dwell, and a UGV's post-settling
    recording are all one of these rows. Detection is then a matter of pairing
    calls with the intervals that were live when they were emitted -- rather
    than, as in the legacy path, offering each call only to its own home site.

    Structure-of-arrays: every field below is length ``M`` except ``sensors``,
    which is a small lookup indexed by ``sensor_index``.

    Attributes
    ----------
    receiver_id:
        Stable identity of the physical receiver. Repeats across the occasions
        of one static station, or across the passes of one mobile waypoint.
    interval_id:
        Unique per row.
    platform:
        Engine platform class producing these intervals.
    receiver_target_site_id:
        Support cell the receiver targets. For a UGV this is the *target* cell,
        while ``x_m``/``y_m`` are the graph-snapped realized position -- the two
        are deliberately kept separate.
    x_m, y_m, z_m:
        Realized recording position. ``z_m`` is height above local ground.
    active_start_s, active_end_s:
        Half-open activity window ``[start, end)``.
    occasion_index:
        Index along the occasion (``K``) axis of the resulting
        :class:`DetectionHistory`.
    sensor_index:
        Index into ``sensors``.
    platform_mode:
        Mode driving self-noise (``"static"``, ``"hover"``, ``"landed"``,
        ``"recording"``, ``"settling"``, ``"transit"``).
    platform_noise_db:
        Mode-dependent platform self-noise; ``-inf`` when silent or when
        acoustic masking is disabled.
    sensor_gain_db:
        Continuous SNR bonus from a heavier payload (UGV), 0 dB otherwise.
    is_recording:
        Whether the interval actually records. ``False`` marks presence-only
        intervals -- a platform that is nearby and disturbing animals but not
        yet listening, e.g. approach and settling -- which the disturbance model
        consumes but detection ignores.
    """

    receiver_id: np.ndarray
    interval_id: np.ndarray
    platform: str
    receiver_target_site_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    active_start_s: np.ndarray
    active_end_s: np.ndarray
    occasion_index: np.ndarray
    sensor_index: np.ndarray
    sensors: list[Any]
    platform_mode: np.ndarray
    platform_noise_db: np.ndarray
    sensor_gain_db: np.ndarray
    is_recording: np.ndarray

    _ARRAY_FIELDS = (
        "receiver_id",
        "interval_id",
        "receiver_target_site_id",
        "x_m",
        "y_m",
        "z_m",
        "active_start_s",
        "active_end_s",
        "occasion_index",
        "sensor_index",
        "platform_mode",
        "platform_noise_db",
        "sensor_gain_db",
        "is_recording",
    )

    def __post_init__(self) -> None:
        _check_equal_length({name: len(getattr(self, name)) for name in self._ARRAY_FIELDS})
        if len(self) and np.any(self.active_end_s < self.active_start_s):
            raise ValueError("every interval must satisfy active_end_s >= active_start_s")
        if len(self) and np.any(self.sensor_index >= len(self.sensors)):
            raise ValueError("sensor_index out of range for the supplied sensors list")

    def __len__(self) -> int:
        return len(self.receiver_id)

    @property
    def n_intervals(self) -> int:
        return len(self)

    @property
    def recording(self) -> ReceiverIntervals:
        """The subset that actually records (excludes presence-only intervals)."""
        return self.select(np.asarray(self.is_recording, dtype=bool))

    def select(self, mask: np.ndarray) -> ReceiverIntervals:
        """Return the subset selected by a boolean mask or index array."""
        return ReceiverIntervals(
            platform=self.platform,
            sensors=self.sensors,
            **{name: getattr(self, name)[mask] for name in self._ARRAY_FIELDS},
        )

    def total_recording_time_s(self) -> float:
        """Summed duration of the recording intervals."""
        if not len(self):
            return 0.0
        recording = np.asarray(self.is_recording, dtype=bool)
        return float(np.sum((self.active_end_s - self.active_start_s)[recording]))


@dataclass
class DetectionHistory:
    """Aggregated species x site x occasion detection array.

    This is the standard input to occupancy-model-style ecological
    inference: a binary/count detection array plus the covariates needed to
    interpret it.

    Attributes
    ----------
    y:
        Detection array of shape ``(S, J, K)`` -- species (or guild) x site x
        sampling occasion. Values are typically 0/1 but an integer count is
        also accepted.
    species_ids:
        Ordered guild identifiers; length ``S``.
    site_id:
        Integer site identifiers; shape ``(J,)``.
    occasion_time_s:
        Nominal occasion start time, seconds since simulation start; shape
        ``(K,)``.
    z_true:
        True latent occupancy state, shape ``(S, J)``, used for verification
        and occupancy-error metrics (not available to inference algorithms
        operating on real data, but tracked here since this is a simulator).
    site_habitat_covariate:
        Per-site habitat covariate, shape ``(J,)``.
    guild_vertical_mean_m:
        Per-guild mean source height above ground, shape ``(S,)``, used for
        vertical-guild-bias metrics.
    """

    y: np.ndarray
    species_ids: list[str]
    site_id: np.ndarray
    occasion_time_s: np.ndarray
    z_true: np.ndarray
    site_habitat_covariate: np.ndarray
    guild_vertical_mean_m: np.ndarray

    def __post_init__(self) -> None:
        if self.y.ndim != 3:
            raise ValueError(f"y must have shape (S, J, K), got ndim={self.y.ndim}")
        s, j, k = self.y.shape

        if len(self.species_ids) != s:
            raise ValueError(
                f"len(species_ids) ({len(self.species_ids)}) must equal y.shape[0] ({s})"
            )
        if self.site_id.shape != (j,):
            raise ValueError(f"site_id must have shape ({j},), got {self.site_id.shape}")
        if self.occasion_time_s.shape != (k,):
            raise ValueError(
                f"occasion_time_s must have shape ({k},), got {self.occasion_time_s.shape}"
            )
        if self.z_true.shape != (s, j):
            raise ValueError(f"z_true must have shape ({s}, {j}), got {self.z_true.shape}")
        if self.site_habitat_covariate.shape != (j,):
            raise ValueError(
                "site_habitat_covariate must have shape "
                f"({j},), got {self.site_habitat_covariate.shape}"
            )
        if self.guild_vertical_mean_m.shape != (s,):
            raise ValueError(
                f"guild_vertical_mean_m must have shape ({s},), got "
                f"{self.guild_vertical_mean_m.shape}"
            )

    @property
    def n_species(self) -> int:
        """Number of species/guilds (``S``)."""
        return self.y.shape[0]

    @property
    def n_sites(self) -> int:
        """Number of sites (``J``)."""
        return self.y.shape[1]

    @property
    def n_occasions(self) -> int:
        """Number of sampling occasions (``K``)."""
        return self.y.shape[2]


@dataclass
class Waypoint:
    """A single UAV mission stop: a site to fly to and record at.

    Attributes
    ----------
    site_id:
        Integer identifier of the site/candidate location.
    x_m, y_m:
        Ground-plane waypoint position.
    z_m:
        Recording altitude, absolute (i.e. height above the coordinate-system
        origin's vertical datum, not height-above-ground): local ground
        elevation plus `UAVCfg.recording_altitude_m` for a hovering
        waypoint, or local ground/canopy elevation for a landed one.
    mode:
        Recording mode at this waypoint: ``"hover"`` or ``"landed"``.
    """

    site_id: int
    x_m: float
    y_m: float
    z_m: float
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in ("hover", "landed"):
            raise ValueError(f"mode must be 'hover' or 'landed', got {self.mode!r}")


@dataclass
class Route:
    """An ordered UAV mission route: a sequence of waypoints plus a base.

    Parallel arrays of length ``n_waypoints``; index ``i`` across all array
    fields refers to the same waypoint, in visitation order.

    Attributes
    ----------
    site_id:
        Integer site identifiers, in visitation order.
    x_m, y_m, z_m:
        Waypoint positions (see :class:`Waypoint` for the ``z_m``
        convention), in visitation order.
    mode:
        Per-waypoint recording mode (``"hover"`` or ``"landed"``), in
        visitation order.
    base_x_m, base_y_m:
        Launch/return-to-base ground-plane position.
    """

    site_id: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    mode: np.ndarray
    base_x_m: float
    base_y_m: float

    def __post_init__(self) -> None:
        _check_equal_length(
            {
                "site_id": len(self.site_id),
                "x_m": len(self.x_m),
                "y_m": len(self.y_m),
                "z_m": len(self.z_m),
                "mode": len(self.mode),
            }
        )

    def __len__(self) -> int:
        return len(self.site_id)

    @property
    def n_waypoints(self) -> int:
        """Number of waypoints in this route."""
        return len(self)

    @classmethod
    def empty(cls, base_x_m: float, base_y_m: float) -> Route:
        """Construct a zero-waypoint :class:`Route` anchored at the given base."""
        empty_int = np.empty(0, dtype=np.int64)
        empty_float = np.empty(0, dtype=np.float64)
        empty_mode = np.empty(0, dtype=object)
        return cls(
            site_id=empty_int,
            x_m=empty_float,
            y_m=empty_float.copy(),
            z_m=empty_float.copy(),
            mode=empty_mode,
            base_x_m=base_x_m,
            base_y_m=base_y_m,
        )


@dataclass
class MissionLog:
    """Summary outcome of one executed UAV mission.

    Attributes
    ----------
    distance_m:
        Total horizontal transit distance flown (base -> waypoints -> base).
    flight_time_s:
        Total time spent in flight (transit plus takeoff/landing maneuvers),
        excluding recording dwell time.
    recording_time_s:
        Total time spent recording across all visited waypoints (sum of
        per-waypoint dwell durations actually completed).
    energy_wh:
        Total energy consumed by the mission.
    energy_reserve_wh:
        Battery energy remaining at mission end (should be >= 0 and, absent
        a reserve violation, >= the configured return reserve).
    returned_to_base:
        Whether the platform completed the return-to-base leg.
    reserve_violated:
        Whether the mission would have needed to dip into the configured
        return-energy reserve (an invariant violation the engine must avoid
        by terminating the mission early).
    waypoints_planned:
        Number of waypoints the route policy selected for this mission.
    waypoints_visited:
        Number of waypoints actually reached and recorded at before the
        mission ended.
    n_return_events:
        Number of return-to-base events during the mission (>1 for
        multi-sortie missions with recharge/battery-swap; 1 for the
        single-sortie baseline).
    """

    distance_m: float
    flight_time_s: float
    recording_time_s: float
    energy_wh: float
    energy_reserve_wh: float
    returned_to_base: bool
    reserve_violated: bool
    waypoints_planned: int
    waypoints_visited: int
    n_return_events: int = 1


@dataclass
class UGVMissionLog:
    """Summary outcome of one executed UGV mission (math-model doc §12-13).

    A superset of :class:`MissionLog` tailored to a graph-constrained ground
    mission: unlike the UAV, a UGV mission also tracks a per-waypoint
    settling stage, sites that were unreachable on the traversability graph,
    and the effective (payload-reduced) speed and sensor quality actually
    used for the mission. This is a distinct record from :class:`MissionLog`
    (which remains the UAV contract) rather than a modification of it.

    Attributes
    ----------
    distance_m:
        Total graph-routed transit distance traveled (base -> waypoints ->
        base), following traversability-graph edges rather than straight
        lines.
    travel_time_s:
        Total time spent in transit between waypoints (and to/from base),
        excluding settling and recording time.
    settling_time_s:
        Total time spent settling (mechanical/vibration settle-down after
        arrival, before recording) across all visited waypoints.
    recording_time_s:
        Total time spent recording across all visited waypoints (sum of
        per-waypoint dwell durations actually completed).
    energy_wh:
        Total energy consumed by the mission.
    energy_reserve_wh:
        Battery energy remaining at mission end (should be >= 0 and, absent
        a reserve violation, >= the configured return reserve).
    returned_to_base:
        Whether the platform completed the return-to-base leg.
    reserve_violated:
        Whether the mission would have needed to dip into the configured
        return-energy reserve (an invariant violation the engine must avoid
        by terminating the mission early).
    waypoints_planned:
        Number of waypoints the route policy selected for this mission.
    waypoints_visited:
        Number of waypoints actually reached, settled, and recorded at
        before the mission ended.
    waypoints_inaccessible:
        Number of planned waypoints that could not be reached on the
        traversability graph (disconnected component or no passable path).
    inaccessible_site_ids:
        Integer site identifiers of the inaccessible waypoints, for
        diagnostics.
    effective_speed_ms:
        Payload-reduced transit speed actually used for this mission (see
        ``UGVCfg.speed_payload_decay_per_kg``, eq. 98), i.e. ``v_max(m)``,
        not the unladen ``max_speed_ms``.
    sensor_quality:
        Payload-dependent sensor-quality figure actually used for this
        mission (see ``UGVCfg.sensor_quality_gain_per_kg``, eq. 97).
    """

    distance_m: float
    travel_time_s: float
    settling_time_s: float
    recording_time_s: float
    energy_wh: float
    energy_reserve_wh: float
    returned_to_base: bool
    reserve_violated: bool
    waypoints_planned: int
    waypoints_visited: int
    waypoints_inaccessible: int
    inaccessible_site_ids: list[int]
    effective_speed_ms: float
    sensor_quality: float


__all__ = [
    "CallSet",
    "DetectionHistory",
    "DetectionResult",
    "MissionLog",
    "Route",
    "SourcePopulation",
    "StationLayout",
    "UGVMissionLog",
    "Waypoint",
]

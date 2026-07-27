"""Mode-dependent platform self-noise levels.

CLAUDE.md requires mode-dependent platform noise ("static recording; UAV
transit; UAV hover; UAV landed or perched; UGV transit; UGV stationary;
onboard-computer or fan noise") and that acoustic power be combined
correctly rather than adding decibel values arithmetically (see
:mod:`forest_acoustics.acoustics.masking`).

Milestone-2 scope note: only the static pipeline is being verified in this
milestone, so only the ``"static"`` mode is exercised by tests and by
:func:`forest_acoustics.acoustics.observe_calls`. The UAV/UGV entries below
are provisional placeholders reserved for Milestones 3-4 and are not yet
backed by any measurement or platform-specific model; they exist so the
mapping's key set is stable now and later platform subagents can refine the
values without changing the interface.
"""

from __future__ import annotations

__all__ = ["PLATFORM_NOISE_DB", "platform_noise_db"]

#: Provisional mode -> self-noise (dB) mapping.
#:
#: ``"static"`` is ``-inf`` (zero acoustic power): a static station, once
#: deployed, has no recurrent motor/motion self-noise source during
#: recording (a one-time deployment disturbance is modeled separately, see
#: `StaticStationCfg.deploy_disturbance_db`, and is a *behavioral*
#: disturbance term, not sensor self-noise).
#:
#: The UAV/UGV values are placeholder order-of-magnitude figures only
#: (documented here, not derived from any measurement) pending the UAV/UGV
#: platform subagents (Milestones 3-4).
PLATFORM_NOISE_DB: dict[str, float] = {
    "static": float("-inf"),
    "uav_hover": 65.0,
    "uav_transit": 75.0,
    "uav_landed": 45.0,
    "ugv_transit": 55.0,
    "ugv_stationary": 35.0,
}


def platform_noise_db(mode: str) -> float:
    """Self-noise level, in dB, for platform operating ``mode``.

    Raises
    ------
    ValueError
        If ``mode`` is not one of :data:`PLATFORM_NOISE_DB`'s keys.
    """
    try:
        return PLATFORM_NOISE_DB[mode]
    except KeyError:
        raise ValueError(
            f"Unknown platform noise mode {mode!r}; expected one of {sorted(PLATFORM_NOISE_DB)}"
        ) from None

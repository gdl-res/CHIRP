"""Call-rate suppression as thinning of a pre-generated `CallSet`.

Design (paired-latent-truth MVP, per the task-level assumption this module
implements): the undisturbed `CallSet` is generated once by
:mod:`forest_acoustics.ecology.calling`. A platform present near a caller
during a recording window suppresses some of those calls. This is modeled as
independent thinning: each call is dropped with probability equal to the
instantaneous fractional suppression at its (position, emission time), given
the platform's position and arrival time. This keeps the platform an
intervention on the latent calling process (math-model doc §7) while
preserving the shared undisturbed/disturbed paired design used elsewhere in
the simulator (the same draw of calls underlies both the disturbed and
undisturbed observation paths).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .exposure import exposure_factor

if TYPE_CHECKING:
    from forest_acoustics.config.models import DisturbanceCfg
    from forest_acoustics.simulation.records import CallSet

__all__ = ["apply_suppression", "suppression_probability"]


def suppression_probability(
    calls: CallSet,
    platform_x_m: ArrayLike,
    platform_y_m: ArrayLike,
    platform_z_m: ArrayLike,
    arrival_time_s: float,
    cfg: DisturbanceCfg,
) -> NDArray[np.float64]:
    """Per-call probability of behavioral suppression given a platform visit.

    ``cfg.suppression_amplitude * exposure_factor(horizontal distance to
    platform, call z vs. platform z, cfg.radius_m, cfg.vertical_scale_m) *
    exp(-(t_s - arrival_time_s) / cfg.recovery_time_s)``, clipped to
    ``[0, 1]``. Calls emitted before the platform arrives
    (``t_s < arrival_time_s``) get probability ``0`` (the platform has not
    yet begun to influence the caller).

    Args:
        calls: the (undisturbed) call events to evaluate; one probability is
            returned per call.
        platform_x_m: platform ground-plane x position, meters. Scalar or
            broadcastable array.
        platform_y_m: platform ground-plane y position, meters.
        platform_z_m: platform height above local ground, meters.
        arrival_time_s: time the platform arrives/begins influencing the
            site, seconds since simulation start.
        cfg: disturbance configuration (`suppression_amplitude`, `radius_m`,
            `recovery_time_s`, `vertical_scale_m`).

    Returns:
        Array of length ``len(calls)``, values in ``[0, 1]``.
    """
    dx = calls.x_m - np.asarray(platform_x_m, dtype=np.float64)
    dy = calls.y_m - np.asarray(platform_y_m, dtype=np.float64)
    horizontal_distance_m = np.sqrt(dx**2 + dy**2)

    exposure = exposure_factor(
        horizontal_distance_m,
        calls.z_m,
        platform_z_m,
        cfg.radius_m,
        cfg.vertical_scale_m,
    )

    elapsed_s = calls.t_s - arrival_time_s
    before_arrival = elapsed_s < 0.0
    elapsed_clipped = np.clip(elapsed_s, a_min=0.0, a_max=None)

    p = cfg.suppression_amplitude * exposure * np.exp(-elapsed_clipped / cfg.recovery_time_s)
    p = np.where(before_arrival, 0.0, p)
    return np.clip(p, 0.0, 1.0)


def apply_suppression(
    calls: CallSet,
    platform_x_m: ArrayLike,
    platform_y_m: ArrayLike,
    platform_z_m: ArrayLike,
    arrival_time_s: float,
    cfg: DisturbanceCfg,
    gen: np.random.Generator,
) -> CallSet:
    """Thin `calls` by independent Bernoulli draws against suppression probability.

    If disturbance or behavioral suppression is disabled, or
    ``cfg.suppression_amplitude == 0`` (no-op amplitude), `calls` is returned
    unchanged (identity) -- no random draws are consumed in that case.
    Otherwise each call is independently kept with probability
    ``1 - suppression_probability(...)`` (i.e. dropped with probability
    ``suppression_probability(...)``), via one uniform draw per call from
    `gen`.

    Args:
        calls: the undisturbed call events to thin.
        platform_x_m: platform ground-plane x position, meters.
        platform_y_m: platform ground-plane y position, meters.
        platform_z_m: platform height above local ground, meters.
        arrival_time_s: time the platform arrives/begins influencing the
            site, seconds since simulation start.
        cfg: disturbance configuration.
        gen: an injected random generator (e.g.
            ``SeedManager.generator("disturbance")``). Never the numpy
            global RNG.

    Returns:
        A new `CallSet` containing only the retained calls (or `calls`
        itself, unchanged, in the no-op case above).
    """
    if not cfg.enabled or not cfg.behavioral_suppression or cfg.suppression_amplitude == 0.0:
        return calls

    p = suppression_probability(
        calls, platform_x_m, platform_y_m, platform_z_m, arrival_time_s, cfg
    )
    draws = gen.random(len(calls))
    keep_mask = draws >= p
    return calls.select(keep_mask)

"""Post-arrival exponential recovery of calling activity (math-model doc §7.5).

Once a disturbing platform is present, the fraction of baseline calling
activity remaining decays toward ``1 - amplitude`` and then recovers back
toward baseline (``1.0``) exponentially with elapsed time, at a rate set by
``recovery_time_s`` (``tau`` in §7.5). This module implements only the
elapsed-time shape of that recovery; :mod:`.suppression` combines it with
the spatial :mod:`.exposure` kernel to get a per-call suppression
probability.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["recovery_multiplier", "suppression_at_elapsed"]


def recovery_multiplier(
    elapsed_s: ArrayLike, amplitude: float, recovery_time_s: float
) -> NDArray[np.float64]:
    """Fraction of baseline calling activity present at `elapsed_s` (§7.5).

    ``1 - amplitude * exp(-elapsed_s / recovery_time_s)``, defined for
    ``elapsed_s >= 0``. Equal to ``1 - amplitude`` at ``elapsed_s == 0``
    (maximum suppression, at the moment of arrival/exposure onset) and
    approaches ``1.0`` (full recovery) as ``elapsed_s -> inf``. Always in
    ``[1 - amplitude, 1]``. A larger `recovery_time_s` slows the approach to
    baseline (the multiplier is smaller at any fixed positive `elapsed_s`).

    Args:
        elapsed_s: time elapsed since the platform's arrival/exposure onset,
            seconds. Scalar or array; values are expected ``>= 0`` (negative
            inputs are not clipped here -- callers such as
            :func:`.suppression.suppression_probability` are responsible for
            gating out-of-window calls before this point).
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``
            (``DisturbanceCfg.suppression_amplitude``).
        recovery_time_s: exponential recovery time constant, seconds, ``tau``
            in §7.5 (``DisturbanceCfg.recovery_time_s``). Must be ``> 0``.

    Returns:
        Array (matching ``elapsed_s``'s shape) of multipliers in
        ``[1 - amplitude, 1]``.
    """
    t = np.asarray(elapsed_s, dtype=np.float64)
    return 1.0 - amplitude * np.exp(-t / recovery_time_s)


def suppression_at_elapsed(
    elapsed_s: ArrayLike, amplitude: float, recovery_time_s: float
) -> NDArray[np.float64]:
    """Fraction of baseline calling activity SUPPRESSED at `elapsed_s`.

    ``amplitude * exp(-elapsed_s / recovery_time_s)``, equal to
    ``1 - recovery_multiplier(elapsed_s, amplitude, recovery_time_s)``.
    Always in ``[0, amplitude]``; ``amplitude`` at ``elapsed_s == 0``,
    decaying to ``0`` as ``elapsed_s -> inf``.

    Args:
        elapsed_s: time elapsed since the platform's arrival/exposure onset,
            seconds. Scalar or array; expected ``>= 0`` (see
            :func:`recovery_multiplier`).
        amplitude: maximum fractional suppression, ``A`` in ``[0, 1]``.
        recovery_time_s: exponential recovery time constant, seconds. Must
            be ``> 0``.

    Returns:
        Array (matching ``elapsed_s``'s shape) of suppressed fractions in
        ``[0, amplitude]``.
    """
    t = np.asarray(elapsed_s, dtype=np.float64)
    return amplitude * np.exp(-t / recovery_time_s)

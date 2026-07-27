"""Frequency-aware-in-signature, diel-varying ambient (environmental) noise.

This is the Milestone-2 Minimum Viable Model: a species-band noise level
rather than a full spectrum (CLAUDE.md: "The minimum implementation may use
species-band noise rather than full spectra"). ``center_frequency_hz`` is
accepted by :meth:`AmbientNoiseModel.level_db` for interface stability with
:mod:`forest_acoustics.acoustics` (which will call it per call-band), but the
MVP level is frequency-flat; a habitat- or frequency-dependent term can be
added later without changing the call signature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["AmbientNoiseModel"]


@dataclass(frozen=True)
class AmbientNoiseModel:
    """Ambient noise level statistics for one scenario.

    Attributes:
        base_db: mean ambient noise level, in dB.
        diel_amplitude_db: amplitude of the time-of-day (diel) cosine term,
            in dB. ``0`` disables diel variation. Must be >= 0.
        stochastic_sd_db: standard deviation of additive stochastic
            variation, in dB. ``0`` disables stochastic variation. Must be
            >= 0.

    The diel term peaks (``+diel_amplitude_db``) at local time ``t_s = 0``
    (and every 86400 s / 24 h multiple thereafter): ``diel_term_db =
    diel_amplitude_db * cos(2*pi*(t_s / 86400))``. No additional phase
    parameter is exposed because
    :class:`forest_acoustics.config.models.AmbientNoiseCfg` does not carry
    one; a phase shift can be added later as an optional field without
    breaking this default (phase = 0).
    """

    base_db: float
    diel_amplitude_db: float = 0.0
    stochastic_sd_db: float = 0.0

    def __post_init__(self) -> None:
        if self.diel_amplitude_db < 0:
            raise ValueError(f"diel_amplitude_db must be >= 0, got {self.diel_amplitude_db}")
        if self.stochastic_sd_db < 0:
            raise ValueError(f"stochastic_sd_db must be >= 0, got {self.stochastic_sd_db}")

    @overload
    def level_db(
        self,
        center_frequency_hz: float,
        t_s: float,
        rng: np.random.Generator | None = None,
    ) -> float: ...
    @overload
    def level_db(
        self,
        center_frequency_hz: ArrayLike,
        t_s: ArrayLike,
        rng: np.random.Generator | None = None,
    ) -> NDArray[np.float64]: ...

    def level_db(
        self,
        center_frequency_hz: ArrayLike,
        t_s: ArrayLike,
        rng: np.random.Generator | None = None,
    ) -> float | NDArray[np.float64]:
        """Return the ambient noise level in dB at ``center_frequency_hz``/``t_s``.

        Accepts scalars or numpy arrays (broadcast together); returns a
        matching scalar float or array. Deterministic (mean-only) when
        ``rng`` is ``None``; when ``rng`` is given and ``stochastic_sd_db >
        0``, independent ``Normal(0, stochastic_sd_db)`` noise is added per
        output element.
        """
        freq_arr = np.asarray(center_frequency_hz, dtype=np.float64)
        t_arr = np.asarray(t_s, dtype=np.float64)

        phase = 2.0 * np.pi * (t_arr / 86400.0)
        diel_term_db = self.diel_amplitude_db * np.cos(phase)
        # `0.0 * freq_arr` folds `center_frequency_hz`'s shape into the
        # broadcast without altering the (currently frequency-flat) value;
        # see the module docstring for the rationale.
        level = self.base_db + diel_term_db + 0.0 * freq_arr

        if rng is not None and self.stochastic_sd_db > 0.0:
            level = level + rng.normal(0.0, self.stochastic_sd_db, size=np.shape(level))

        if np.ndim(center_frequency_hz) == 0 and np.ndim(t_s) == 0:
            return float(level)
        return np.asarray(level, dtype=np.float64)

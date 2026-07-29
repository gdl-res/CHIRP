"""Inhomogeneous-Poisson calling process (CLAUDE.md "Calling process").

The minimum model required by CLAUDE.md is an inhomogeneous Poisson process
whose instantaneous rate may depend on time of day. This module implements:

- :func:`diel_rate_factor`: the (unitless) time-of-day shape of the rate;
- :func:`expected_calls`: the integral of the instantaneous rate over a
  window, used as the Poisson mean for that window;
- :func:`generate_calls`: draws per-source call counts, emission times, and
  source attributes, assembling a single
  :class:`~forest_acoustics.simulation.records.CallSet`.

Diel normalization (explicit assumption)
-----------------------------------------
``diel_rate_factor`` peaks at ``1.0`` at ``diel_peak_hour`` (a wrapped/
circular Gaussian bump) rather than being normalized to integrate to ``1``
over 24 hours. Consequently ``calling.base_rate_per_hour`` is the guild's
*peak-hour* instantaneous call rate, not its 24-hour-average rate, for the
``"gaussian"`` diel shape. This is simpler to configure directly (peak
chorus intensity is the ecologically legible quantity) and is documented
here per CLAUDE.md's "Transparent assumptions" requirement rather than
hidden as a correction factor. The ``"uniform"`` diel shape has
``diel_rate_factor == 1`` everywhere, so ``base_rate_per_hour`` is exactly
the (constant) instantaneous rate in that case.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from forest_acoustics.config import CallingCfg, SpeciesConfig
from forest_acoustics.simulation.records import CallSet, SourcePopulation

__all__ = ["diel_rate_factor", "expected_calls", "generate_calls"]

#: Number of samples used by the trapezoidal numeric integration in
#: `expected_calls`, per hour of window length (floored to at least 2 total
#: samples). One-minute resolution is far finer than the narrowest
#: configured `diel_width_hour` in the default guild configs.
_INTEGRATION_SAMPLES_PER_HOUR = 60.0

#: Minimum number of probe points used to estimate the peak of
#: `diel_rate_factor` over an arbitrary window for rejection sampling.
_MIN_TIME_PROBES = 200

#: Maximum number of rejection-sampling rounds for diel-weighted emission
#: times before giving up (would only be hit for a pathologically narrow
#: `diel_width_hour` relative to the requested window).
_MAX_REJECTION_ROUNDS = 2000

#: Temporal-regime transform (Priority-1 "Temporal" factor). ``"rare"`` scales
#: every guild's calling rate down and tightens its diel window, making calling
#: both rarer and more temporally concentrated; ``"common"`` leaves the guild's
#: configured calling unchanged.
_RARE_RATE_SCALE = 0.2
_RARE_WIDTH_SCALE = 0.5


def _regime_calling(calling: CallingCfg, temporal_regime: str) -> CallingCfg:
    """Apply the temporal regime to one guild's calling config.

    ``"common"`` returns the config unchanged. ``"rare"`` scales
    ``base_rate_per_hour`` by :data:`_RARE_RATE_SCALE` and (for a ``"gaussian"``
    diel shape) ``diel_width_hour`` by :data:`_RARE_WIDTH_SCALE`, so rare
    communities call less and in a narrower window.
    """
    if temporal_regime != "rare":
        return calling
    update: dict[str, float] = {"base_rate_per_hour": calling.base_rate_per_hour * _RARE_RATE_SCALE}
    if calling.diel == "gaussian":
        update["diel_width_hour"] = calling.diel_width_hour * _RARE_WIDTH_SCALE
    return calling.model_copy(update=update)


def diel_rate_factor(calling: CallingCfg, t_s: ArrayLike) -> NDArray[np.float64]:
    """Unitless time-of-day factor multiplying the base calling rate.

    ``"uniform"``: constant ``1.0`` at every time.

    ``"gaussian"``: a circular (wrapped) Gaussian bump peaking at ``1.0`` at
    ``diel_peak_hour`` with standard deviation ``diel_width_hour`` hours,
    wrapped around the 24-hour clock (so a peak near midnight does not
    create a spurious discontinuity).

    Args:
        calling: the guild's calling configuration.
        t_s: time(s), in seconds since simulation start. Scalar or array.

    Returns:
        Array (matching ``t_s``'s broadcast shape) of factors, always
        ``>= 0``.
    """
    t = np.asarray(t_s, dtype=np.float64)
    if calling.diel == "uniform":
        return np.ones_like(t, dtype=np.float64)

    hour = np.mod(t / 3600.0, 24.0)
    delta = np.abs(hour - calling.diel_peak_hour)
    delta = np.minimum(delta, 24.0 - delta)
    return np.exp(-0.5 * (delta / calling.diel_width_hour) ** 2)


def expected_calls(calling: CallingCfg, t_start_s: float, t_end_s: float) -> float:
    """Expected number of calls over ``[t_start_s, t_end_s]`` for one guild.

    Numerically integrates the instantaneous rate
    ``base_rate_per_hour / 3600 * diel_rate_factor(calling, t)`` over the
    window via the trapezoidal rule.

    Args:
        calling: the guild's calling configuration.
        t_start_s: window start, seconds since simulation start.
        t_end_s: window end, seconds since simulation start.

    Returns:
        The (non-negative) expected call count; ``0.0`` if the window is
        empty or non-positive-length.
    """
    if t_end_s <= t_start_s:
        return 0.0

    duration_hours = (t_end_s - t_start_s) / 3600.0
    n_samples = max(2, int(np.ceil(duration_hours * _INTEGRATION_SAMPLES_PER_HOUR)) + 1)
    t = np.linspace(t_start_s, t_end_s, n_samples)
    rate_per_s = (calling.base_rate_per_hour / 3600.0) * diel_rate_factor(calling, t)
    return float(np.trapezoid(rate_per_s, t))


def _sample_diel_weighted_times(
    calling: CallingCfg,
    t_start_s: float,
    t_end_s: float,
    n: int,
    gen: np.random.Generator,
) -> NDArray[np.float64]:
    """Draw ``n`` emission times in ``[t_start_s, t_end_s]`` weighted by diel shape.

    Uses rejection sampling (thinning) against the actual peak of
    `diel_rate_factor` over the requested window (not just its global peak),
    so this converges even for windows that never reach `diel_peak_hour`.
    """
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if calling.diel == "uniform":
        return gen.uniform(t_start_s, t_end_s, size=n)

    probe_t = np.linspace(t_start_s, t_end_s, max(_MIN_TIME_PROBES, n))
    max_factor = float(np.max(diel_rate_factor(calling, probe_t)))
    if max_factor <= 0.0:
        max_factor = 1.0

    accepted: list[NDArray[np.float64]] = []
    n_accepted = 0
    for _ in range(_MAX_REJECTION_ROUNDS):
        remaining = n - n_accepted
        if remaining <= 0:
            break
        batch_size = max(remaining * 4, 64)
        candidates = gen.uniform(t_start_s, t_end_s, size=batch_size)
        u = gen.random(batch_size)
        keep = candidates[u < diel_rate_factor(calling, candidates) / max_factor]
        accepted.append(keep)
        n_accepted += keep.shape[0]

    times = np.concatenate(accepted) if accepted else np.empty(0, dtype=np.float64)
    if times.shape[0] < n:
        # Pathological fallback (should not occur for configured diel
        # widths): top up with unweighted uniform draws rather than raising,
        # so `generate_calls` never silently loses calls.
        shortfall = n - times.shape[0]
        times = np.concatenate([times, gen.uniform(t_start_s, t_end_s, size=shortfall)])
    return times[:n]


def generate_calls(
    species: SpeciesConfig,
    sources: SourcePopulation,
    t_start_s: float,
    t_end_s: float,
    gen: np.random.Generator,
    temporal_regime: str = "common",
) -> CallSet:
    """Generate all call events emitted by ``sources`` over ``[t_start_s, t_end_s]``.

    For each source: draws a call count ~ ``Poisson(expected_calls(...))``
    for its guild, draws that many emission times weighted by the guild's
    diel shape, and draws per-call source attributes (level, center
    frequency, bandwidth, duration) from the guild's `SourceCfg`
    distributions.

    Args:
        species: the community of guilds (``species.guilds``, guild order
            must match ``sources.species_ids``/``sources.species_index``).
        sources: the caller population (one row per latent source), e.g.
            from :func:`forest_acoustics.ecology.source.place_sources`.
        t_start_s: window start, seconds since simulation start.
        t_end_s: window end, seconds since simulation start.
        gen: an injected random generator (e.g.
            ``SeedManager.generator("calls")``). Never the numpy global RNG.

    Returns:
        A single :class:`CallSet` concatenating every source's calls (empty,
        via :meth:`CallSet.empty`, if there are no sources, no guilds with a
        positive rate, or a non-positive window).
    """
    species_ids = list(sources.species_ids)
    n_sources = len(sources)
    n_guilds = len(species.guilds)

    if n_sources == 0 or t_end_s <= t_start_s:
        return CallSet.empty(species_ids)

    # Apply the temporal regime once per guild, then use the transformed calling
    # config consistently for both the expected-count integral and the
    # diel-weighted emission-time sampling below.
    callings = [
        _regime_calling(species.guilds[s].calling, temporal_regime) for s in range(n_guilds)
    ]

    expected_per_guild = np.array(
        [expected_calls(callings[s], t_start_s, t_end_s) for s in range(n_guilds)],
        dtype=np.float64,
    )

    lam = expected_per_guild[sources.species_index]
    counts = gen.poisson(lam)

    total_calls = int(counts.sum())
    if total_calls == 0:
        return CallSet.empty(species_ids)

    species_index = np.repeat(sources.species_index, counts).astype(np.int64)
    source_id = np.repeat(sources.source_id, counts).astype(np.int64)
    x_m = np.repeat(sources.x_m, counts)
    y_m = np.repeat(sources.y_m, counts)
    z_m = np.repeat(sources.z_m, counts)

    t_s = np.empty(total_calls, dtype=np.float64)
    level_db = np.empty(total_calls, dtype=np.float64)
    center_frequency_hz = np.empty(total_calls, dtype=np.float64)
    bandwidth_hz = np.empty(total_calls, dtype=np.float64)
    duration_s = np.empty(total_calls, dtype=np.float64)

    for s in range(n_guilds):
        mask = species_index == s
        n = int(np.count_nonzero(mask))
        if n == 0:
            continue
        guild = species.guilds[s]
        src_cfg = guild.source

        t_s[mask] = _sample_diel_weighted_times(callings[s], t_start_s, t_end_s, n, gen)

        level_db[mask] = (
            gen.normal(src_cfg.level_db_mean, src_cfg.level_db_sd, size=n)
            if src_cfg.level_db_sd > 0.0
            else src_cfg.level_db_mean
        )

        freq_draw = (
            gen.normal(src_cfg.center_frequency_hz, src_cfg.center_frequency_sd_hz, size=n)
            if src_cfg.center_frequency_sd_hz > 0.0
            else np.full(n, src_cfg.center_frequency_hz)
        )
        center_frequency_hz[mask] = np.clip(freq_draw, a_min=1e-6, a_max=None)

        bandwidth_hz[mask] = src_cfg.bandwidth_hz

        duration_draw = (
            gen.normal(src_cfg.duration_s_mean, src_cfg.duration_s_sd, size=n)
            if src_cfg.duration_s_sd > 0.0
            else np.full(n, src_cfg.duration_s_mean)
        )
        duration_s[mask] = np.clip(duration_draw, a_min=1e-6, a_max=None)

    return CallSet(
        species_index=species_index,
        source_id=source_id,
        t_s=t_s,
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        level_db=level_db,
        center_frequency_hz=center_frequency_hz,
        bandwidth_hz=bandwidth_hz,
        duration_s=duration_s,
        species_ids=species_ids,
    )

"""Unit tests for the Milestone-2 latent ecological source model:
occupancy, vertical source height, source placement, and the calling
process (`forest_acoustics.ecology`).
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config import CallingCfg, GuildCfg, SpeciesConfig, VerticalCfg, load_config
from forest_acoustics.ecology import (
    HOME_RANGE_RADIUS_M,
    assign_occupancy,
    diel_rate_factor,
    expected_calls,
    generate_calls,
    occupancy_probability,
    place_sources,
    sample_source_height,
)
from forest_acoustics.environment import Environment, build_environment
from forest_acoustics.simulation.records import SourcePopulation, StationLayout
from forest_acoustics.simulation.seeds import SeedManager

SPECIES_CONFIG_PATH = "configs/species/default_guilds.yaml"
SMOKE_CONFIG_PATH = "configs/experiments/smoke.yaml"


def _species() -> SpeciesConfig:
    return SpeciesConfig.from_yaml(SPECIES_CONFIG_PATH)


def _tiny_layout(n_sites: int = 6) -> StationLayout:
    """A small, fully synthetic station layout for testing (no placement policy)."""
    site_id = np.arange(n_sites, dtype=np.int64)
    x_m = np.linspace(5.0, 35.0, n_sites)
    y_m = np.linspace(5.0, 35.0, n_sites)
    z_m = np.full(n_sites, 1.5)
    habitat_covariate = np.linspace(-1.0, 1.0, n_sites)
    return StationLayout(
        site_id=site_id, x_m=x_m, y_m=y_m, z_m=z_m, habitat_covariate=habitat_covariate
    )


def _env() -> Environment:
    cfg = load_config(SMOKE_CONFIG_PATH)
    sm = SeedManager(cfg.simulation.master_seed)
    return build_environment(cfg, sm)


# ---------------------------------------------------------------------------
# occupancy
# ---------------------------------------------------------------------------


def test_occupancy_probability_in_unit_interval_and_monotonic() -> None:
    guild = _species().guilds[0]
    assert guild.occupancy.habitat_coef > 0.0  # ground_frog: positive habitat_coef
    covariate = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    psi = occupancy_probability(guild, covariate)
    assert np.all(psi > 0.0) and np.all(psi < 1.0)
    assert np.all(np.diff(psi) > 0.0)  # monotonically increasing in covariate


def test_assign_occupancy_shape_dtype_and_reproducible() -> None:
    species = _species()
    layout = _tiny_layout()
    z1 = assign_occupancy(species, layout.habitat_covariate, np.random.default_rng(0))
    z2 = assign_occupancy(species, layout.habitat_covariate, np.random.default_rng(0))

    assert z1.shape == (len(species.guilds), layout.n_sites)
    assert z1.dtype == np.bool_
    assert np.array_equal(z1, z2)


def _guild_with_intercept(guild_id: str, intercept_logit: float) -> GuildCfg:
    return GuildCfg.model_validate(
        {
            "id": guild_id,
            "occupancy": {"intercept_logit": intercept_logit},
            "vertical": {"z_min_m": 0.0, "z_max_m": 5.0, "mean_m": 1.0, "sd_m": 0.5},
            "calling": {"base_rate_per_hour": 1.0},
            "source": {
                "level_db_mean": 90.0,
                "center_frequency_hz": 1000.0,
                "bandwidth_hz": 200.0,
                "duration_s_mean": 0.3,
            },
        }
    )


def test_assign_occupancy_limiting_cases() -> None:
    high = _guild_with_intercept("always", 50.0)
    low = _guild_with_intercept("never", -50.0)
    species = SpeciesConfig(guilds=[high, low])
    covariate = np.zeros(200)
    z = assign_occupancy(species, covariate, np.random.default_rng(1))
    assert np.all(z[0])
    assert not np.any(z[1])


# ---------------------------------------------------------------------------
# vertical distribution
# ---------------------------------------------------------------------------


def test_sample_source_height_within_bounds_and_below_canopy() -> None:
    vertical = VerticalCfg(z_min_m=0.5, z_max_m=8.0, mean_m=3.0, sd_m=1.5)
    # Low canopy: forces truncation well below the configured z_max_m.
    canopy = np.array([0.6, 1.0, 2.0, 3.0, 6.0, 20.0])
    gen = np.random.default_rng(2)
    heights = sample_source_height(vertical, canopy, gen)

    assert heights.shape == canopy.shape
    assert np.all(heights >= vertical.z_min_m - 1e-9)
    assert np.all(heights <= np.minimum(vertical.z_max_m, canopy) + 1e-9)


def test_sample_source_height_zero_sd_returns_clipped_mean() -> None:
    vertical = VerticalCfg(z_min_m=1.0, z_max_m=10.0, mean_m=15.0, sd_m=0.0)
    canopy = np.array([3.0, 20.0])
    gen = np.random.default_rng(3)
    heights = sample_source_height(vertical, canopy, gen)
    # mean_m=15 is above z_max_m=10 for both, and above canopy=3 for the first.
    assert heights[0] == pytest.approx(3.0)  # clipped to local canopy
    assert heights[1] == pytest.approx(10.0)  # clipped to z_max_m


def test_sample_source_height_never_exceeds_zero_sd_lower_bound() -> None:
    vertical = VerticalCfg(z_min_m=5.0, z_max_m=10.0, mean_m=-3.0, sd_m=0.0)
    canopy = np.array([20.0])
    gen = np.random.default_rng(4)
    heights = sample_source_height(vertical, canopy, gen)
    assert heights[0] == pytest.approx(5.0)  # clipped up to z_min_m


def test_sample_source_height_reproducible() -> None:
    vertical = VerticalCfg(z_min_m=0.0, z_max_m=30.0, mean_m=10.0, sd_m=4.0)
    canopy = np.full(50, 25.0)
    a = sample_source_height(vertical, canopy, np.random.default_rng(7))
    b = sample_source_height(vertical, canopy, np.random.default_rng(7))
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# source placement
# ---------------------------------------------------------------------------


def test_place_sources_one_caller_per_occupied_cell() -> None:
    species = _species()
    layout = _tiny_layout()
    env = _env()
    gen = np.random.default_rng(5)
    z = assign_occupancy(species, layout.habitat_covariate, gen)

    sources = place_sources(species, layout, z, env, gen)

    assert len(sources) == int(z.sum())
    # exactly one source per (guild, site) where Z is True
    for s in range(len(species.guilds)):
        expected_sites = set(layout.site_id[np.nonzero(z[s])[0]].tolist())
        actual_sites = set(sources.site_id[sources.species_index == s].tolist())
        assert actual_sites == expected_sites
        assert int(np.sum(sources.species_index == s)) == len(expected_sites)


def test_place_sources_positions_within_home_range_grid_and_canopy() -> None:
    species = _species()
    layout = _tiny_layout()
    env = _env()
    gen = np.random.default_rng(6)
    z = assign_occupancy(species, layout.habitat_covariate, gen)
    sources = place_sources(species, layout, z, env, gen)
    assert len(sources) > 0

    site_index_of = {int(sid): i for i, sid in enumerate(layout.site_id)}
    for i in range(len(sources)):
        j = site_index_of[int(sources.site_id[i])]
        dx = sources.x_m[i] - layout.x_m[j]
        dy = sources.y_m[i] - layout.y_m[j]
        dist = float(np.hypot(dx, dy))
        assert dist <= HOME_RANGE_RADIUS_M + 1e-6

        assert env.grid.in_bounds(sources.x_m[i], sources.y_m[i])

        local_canopy = float(env.canopy_height_m_at(sources.x_m[i], sources.y_m[i]))
        assert sources.z_m[i] <= local_canopy + 1e-6


def test_place_sources_no_occupied_sites_returns_empty_population() -> None:
    species = _species()
    layout = _tiny_layout()
    env = _env()
    gen = np.random.default_rng(8)
    z = np.zeros((len(species.guilds), layout.n_sites), dtype=np.bool_)
    sources = place_sources(species, layout, z, env, gen)
    assert len(sources) == 0
    assert sources.species_ids == [g.id for g in species.guilds]


# ---------------------------------------------------------------------------
# diel factor / expected calls
# ---------------------------------------------------------------------------


def test_diel_rate_factor_uniform_is_one() -> None:
    calling = CallingCfg(base_rate_per_hour=5.0, diel="uniform")
    t = np.array([0.0, 1000.0, 50000.0])
    factor = diel_rate_factor(calling, t)
    assert np.array_equal(factor, np.ones_like(t))


def test_diel_rate_factor_gaussian_peaks_near_peak_hour() -> None:
    calling = CallingCfg(
        base_rate_per_hour=5.0, diel="gaussian", diel_peak_hour=6.0, diel_width_hour=2.0
    )
    hours = np.linspace(0.0, 24.0, 241)
    t_s = hours * 3600.0
    factor = diel_rate_factor(calling, t_s)
    assert np.all(factor >= 0.0)
    peak_hour_found = hours[np.argmax(factor)]
    assert peak_hour_found == pytest.approx(6.0, abs=0.15)
    assert factor.max() == pytest.approx(1.0, abs=1e-9)


def test_expected_calls_zero_rate_is_zero() -> None:
    calling = CallingCfg(base_rate_per_hour=0.0, diel="uniform")
    assert expected_calls(calling, 0.0, 3600.0) == pytest.approx(0.0)


def test_expected_calls_uniform_matches_analytic_rate_times_duration() -> None:
    calling = CallingCfg(base_rate_per_hour=10.0, diel="uniform")
    n = expected_calls(calling, 0.0, 7200.0)  # 2 hours
    assert n == pytest.approx(20.0, rel=1e-6)


def test_expected_calls_empty_window_is_zero() -> None:
    calling = CallingCfg(base_rate_per_hour=10.0, diel="uniform")
    assert expected_calls(calling, 100.0, 100.0) == pytest.approx(0.0)
    assert expected_calls(calling, 200.0, 100.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# generate_calls
# ---------------------------------------------------------------------------


def _sources_for_guild(species: SpeciesConfig, guild_index: int, n: int) -> SourcePopulation:
    return SourcePopulation(
        species_index=np.full(n, guild_index, dtype=np.int64),
        source_id=np.arange(n, dtype=np.int64),
        site_id=np.arange(n, dtype=np.int64),
        x_m=np.full(n, 10.0),
        y_m=np.full(n, 10.0),
        z_m=np.full(n, 2.0),
        species_ids=[g.id for g in species.guilds],
    )


def test_generate_calls_zero_rate_gives_empty_call_set() -> None:
    species = _species()
    zero_rate_guild = species.guilds[0].model_copy(
        update={"calling": species.guilds[0].calling.model_copy(update={"base_rate_per_hour": 0.0})}
    )
    species_zero = SpeciesConfig(guilds=[zero_rate_guild, *species.guilds[1:]])
    sources = _sources_for_guild(species_zero, 0, n=20)
    calls = generate_calls(species_zero, sources, 0.0, 3600.0, np.random.default_rng(9))
    assert len(calls) == 0
    assert calls.species_ids == [g.id for g in species_zero.guilds]


def test_generate_calls_no_sources_gives_empty_call_set() -> None:
    species = _species()
    empty_sources = SourcePopulation(
        species_index=np.empty(0, dtype=np.int64),
        source_id=np.empty(0, dtype=np.int64),
        site_id=np.empty(0, dtype=np.int64),
        x_m=np.empty(0),
        y_m=np.empty(0),
        z_m=np.empty(0),
        species_ids=[g.id for g in species.guilds],
    )
    calls = generate_calls(species, empty_sources, 0.0, 3600.0, np.random.default_rng(10))
    assert len(calls) == 0


def test_generate_calls_mean_count_matches_expected_calls() -> None:
    species = _species()
    guild_index = 0  # ground_frog: base_rate_per_hour=20, gaussian diel
    guild = species.guilds[guild_index]
    t_start_s, t_end_s = 0.0, 24 * 3600.0
    lam = expected_calls(guild.calling, t_start_s, t_end_s)

    n_sources = 300
    sources = _sources_for_guild(species, guild_index, n=n_sources)
    calls = generate_calls(species, sources, t_start_s, t_end_s, np.random.default_rng(11))

    mean_count_per_source = len(calls) / n_sources
    assert mean_count_per_source == pytest.approx(lam, rel=0.15)


def test_generate_calls_attributes_finite_and_positive() -> None:
    species = _species()
    guild_index = 1  # understory_bird
    sources = _sources_for_guild(species, guild_index, n=100)
    calls = generate_calls(species, sources, 0.0, 24 * 3600.0, np.random.default_rng(12))

    assert len(calls) > 0
    assert np.isfinite(calls.t_s).all()
    assert np.all(calls.t_s >= 0.0) and np.all(calls.t_s <= 24 * 3600.0)
    assert np.isfinite(calls.level_db).all()
    assert np.isfinite(calls.center_frequency_hz).all() and np.all(calls.center_frequency_hz > 0.0)
    assert np.isfinite(calls.bandwidth_hz).all() and np.all(calls.bandwidth_hz > 0.0)
    assert np.isfinite(calls.duration_s).all() and np.all(calls.duration_s > 0.0)
    assert len(calls) == calls.n_calls == len(calls.species_index) == len(calls.source_id)


def test_generate_calls_reproducible() -> None:
    species = _species()
    sources = _sources_for_guild(species, 2, n=50)
    a = generate_calls(species, sources, 0.0, 3600.0 * 6, np.random.default_rng(13))
    b = generate_calls(species, sources, 0.0, 3600.0 * 6, np.random.default_rng(13))
    assert np.array_equal(a.t_s, b.t_s)
    assert np.array_equal(a.level_db, b.level_db)
    assert np.array_equal(a.center_frequency_hz, b.center_frequency_hz)

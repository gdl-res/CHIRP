"""Tests for the shared platform-independent latent truth (corrective plan sections 4.1, 6).

The central property -- and Gate 1 of the corrective plan -- is that the latent
truth must not depend on any platform setting. `test_digest_is_invariant_under_*`
and `test_truth_is_identical_across_platform_configs` pin it from both ends: the
digest that identifies a truth, and the realized arrays themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.loading import (
    DEFAULT_CONFIG_PATH,
    _deep_merge,
    _load_yaml_mapping,
)
from forest_acoustics.config.models import RunConfig
from forest_acoustics.config.validation import validate_config
from forest_acoustics.simulation.records import EcologicalSupport
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import (
    build_ecological_support,
    build_latent_truth,
    make_truth_id,
    truth_config_digest,
)

PLATFORM_CONFIGS = {
    "static": "configs/platforms/static_default.yaml",
    "uav": "configs/platforms/uav_default.yaml",
    "ugv": "configs/platforms/ugv_default.yaml",
}


def make_config(**overrides: dict) -> RunConfig:
    """A small, fast scenario config with one platform enabled."""
    base = {
        "simulation": {"duration_s": 3600, "replications": 2, "master_seed": 4321},
        "environment": {"width_m": 400, "height_m": 400, "resolution_m": 20},
        "community": {"species_config": "configs/species/balanced.yaml"},
        "platforms": {
            "static": {"enabled": True, "config": PLATFORM_CONFIGS["static"]},
            "uav": {"enabled": False},
            "ugv": {"enabled": False},
        },
        "experiment": {"support": {"spacing_m": 100.0}},
    }
    merged = _deep_merge(_load_yaml_mapping(DEFAULT_CONFIG_PATH), base)
    merged = _deep_merge(merged, overrides)
    cfg = RunConfig.model_validate(merged)
    validate_config(cfg)
    return cfg


def platform_override(platform: str) -> dict:
    platforms = {p: {"enabled": False} for p in PLATFORM_CONFIGS}
    platforms[platform] = {"enabled": True, "config": PLATFORM_CONFIGS[platform]}
    return {"platforms": platforms}


# --------------------------------------------------------------------------
# Ecological support
# --------------------------------------------------------------------------


def test_support_lattice_has_expected_cell_count_and_pitch() -> None:
    cfg = make_config(environment={"width_m": 400, "height_m": 400})
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    support = truth.ecological_support
    assert support.n_sites == 16  # (400 // 100) ** 2
    assert support.spacing_m == 100.0
    assert np.all(support.x_m >= 0.0) and np.all(support.x_m <= 400.0)
    assert np.all(support.y_m >= 0.0) and np.all(support.y_m <= 400.0)


def test_support_density_is_invariant_to_survey_area() -> None:
    """Fixed pitch, not fixed count: abundance must not confound the area factor."""
    densities = []
    for width in (400, 800, 1600):
        cfg = make_config(environment={"width_m": width, "height_m": width})
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        support = build_ecological_support(cfg, build_env(cfg, sm))
        densities.append(support.n_sites / (width * width))
    assert len({round(d, 12) for d in densities}) == 1


def build_env(cfg: RunConfig, sm: SeedManager):
    from forest_acoustics.environment import build_environment

    return build_environment(cfg, sm, gen=sm.stream("truth/landscape"))


def test_site_index_at_round_trips_cell_centres() -> None:
    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    support = build_ecological_support(cfg, build_env(cfg, sm))
    idx = support.site_index_at(support.x_m, support.y_m)
    assert np.array_equal(idx, np.arange(support.n_sites))


def test_site_index_at_maps_offset_positions_to_nearest_cell() -> None:
    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    support = build_ecological_support(cfg, build_env(cfg, sm))
    nudged_x = support.x_m + support.spacing_m * 0.2
    nudged_y = support.y_m + support.spacing_m * 0.2
    assert np.array_equal(
        support.site_index_at(nudged_x, nudged_y), np.arange(support.n_sites)
    )


def test_site_index_at_is_independent_of_the_chunk_size(monkeypatch) -> None:
    """Chunking is a memory bound, not a change of result (records.py).

    The dense (positions x sites) form is 21 GiB for a 30-day, 2 km survey, so
    the search runs in batches; a batch boundary must not alter which site a
    position resolves to, including the tie-break toward the lowest index.
    """
    from forest_acoustics.simulation import records

    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    support = build_ecological_support(cfg, build_env(cfg, sm))
    gen = np.random.default_rng(0)
    n = 257
    x = gen.uniform(-50.0, cfg.environment.width_m + 50.0, size=n)
    y = gen.uniform(-50.0, cfg.environment.height_m + 50.0, size=n)
    # Include exact cell centres and exact midpoints, where ties are possible.
    x = np.concatenate([x, support.x_m, support.x_m + support.spacing_m / 2.0])
    y = np.concatenate([y, support.y_m, support.y_m])

    unchunked = support.site_index_at(x, y)
    for chunk in (1, 2, 7, len(x) - 1, len(x), len(x) + 1):
        monkeypatch.setattr(records, "_SITE_INDEX_CHUNK", chunk)
        assert np.array_equal(support.site_index_at(x, y), unchunked)


def test_support_arrays_are_read_only() -> None:
    cfg = make_config()
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    support = build_ecological_support(cfg, build_env(cfg, sm))
    with pytest.raises(ValueError):
        support.x_m[0] = 999.0


def test_support_rejects_mismatched_array_lengths() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        EcologicalSupport(
            site_id=np.arange(3),
            x_m=np.zeros(3),
            y_m=np.zeros(2),
            ground_z_m=np.zeros(3),
            habitat_covariate=np.zeros(3),
            canopy_height_m=np.zeros(3),
            spacing_m=100.0,
        )


# --------------------------------------------------------------------------
# Gate 1: truth is independent of every platform setting
# --------------------------------------------------------------------------


def test_digest_is_invariant_under_platform_selection() -> None:
    digests = {
        platform: truth_config_digest(make_config(**platform_override(platform)))
        for platform in PLATFORM_CONFIGS
    }
    assert len(set(digests.values())) == 1, digests


@pytest.mark.parametrize(
    "overrides",
    [
        {"experiment": {"budget_type": "equal_cost"}},
        {"experiment": {"budget_type": "equal_labor"}},
        {"experiment": {"sensor_regime": "equal"}},
        {"experiment": {"area_ref_width_m": 400.0}},
        {"experiment": {"static_attrition_rate_per_day": 0.5}},
        {"disturbance": {"enabled": False}},
        {"disturbance": {"behavioral_suppression": False}},
        {"disturbance": {"masking": False}},
        {"platforms": {"static": {"config": "configs/platforms/static_attrition.yaml"}}},
        {"platforms": {"ugv": {"config": "configs/platforms/ugv_array.yaml"}}},
        {"platforms": {"static": {"overrides": {"n_stations": 24}}}},
        {"platforms": {"uav": {"overrides": {"self_noise_hover_db": 35.0, "dwell_s": 2400.0}}}},
        {"platforms": {"ugv": {"overrides": {"sensor": {"array_gain_db": 13.5}}}}},
    ],
    ids=lambda o: str(o)[:60],
)
def test_digest_is_invariant_under_non_truth_settings(overrides: dict) -> None:
    """No platform, budget, sensor or disturbance knob may reach the truth."""
    assert truth_config_digest(make_config(**overrides)) == truth_config_digest(make_config())


@pytest.mark.parametrize(
    "overrides",
    [
        {"environment": {"width_m": 600, "height_m": 600}},
        {"environment": {"canopy": {"mean_height_m": 30.0}}},
        {"community": {"temporal_regime": "rare"}},
        {"community": {"species_config": "configs/species/cryptic.yaml"}},
        {"simulation": {"duration_s": 7200}},
        {"simulation": {"master_seed": 999}},
        {"experiment": {"support": {"spacing_m": 200.0}}},
    ],
    ids=lambda o: str(o)[:60],
)
def test_digest_changes_with_truth_relevant_settings(overrides: dict) -> None:
    assert truth_config_digest(make_config(**overrides)) != truth_config_digest(make_config())


def test_truth_id_is_shared_across_platforms_and_differs_across_replications() -> None:
    ids = {p: make_truth_id(make_config(**platform_override(p)), 0) for p in PLATFORM_CONFIGS}
    assert len(set(ids.values())) == 1
    assert make_truth_id(make_config(), 0) != make_truth_id(make_config(), 1)


def test_truth_is_identical_across_platform_configs() -> None:
    """The realized truth itself, not just its identifier, must be shared.

    This is the defect measured in the WP0 baseline audit, where the same
    scenario produced 20 662 / 6 860 / 3 747 calls for static / UAV / UGV.
    """
    truths = {}
    for platform in PLATFORM_CONFIGS:
        cfg = make_config(**platform_override(platform))
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        truths[platform] = build_latent_truth(cfg, sm)

    reference = truths["static"]
    for platform, truth in truths.items():
        assert truth.truth_id == reference.truth_id, platform
        assert np.array_equal(truth.z_true, reference.z_true), platform
        assert np.array_equal(truth.psi_true, reference.psi_true), platform
        assert np.array_equal(truth.sources.x_m, reference.sources.x_m), platform
        assert np.array_equal(truth.sources.y_m, reference.sources.y_m), platform
        assert np.array_equal(truth.sources.z_m, reference.sources.z_m), platform
        assert len(truth.calls) == len(reference.calls), platform
        assert np.array_equal(truth.calls.t_s, reference.calls.t_s), platform
        assert np.array_equal(truth.calls.x_m, reference.calls.x_m), platform
        assert np.array_equal(
            truth.environment.canopy_height_m, reference.environment.canopy_height_m
        ), platform


# --------------------------------------------------------------------------
# Determinism, shape and immutability
# --------------------------------------------------------------------------


def test_truth_is_reproducible_across_fresh_seed_managers() -> None:
    cfg = make_config()
    a = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(1))
    b = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(1))
    assert np.array_equal(a.z_true, b.z_true)
    assert np.array_equal(a.calls.t_s, b.calls.t_s)
    assert a.truth_id == b.truth_id


def test_replications_produce_different_realizations() -> None:
    cfg = make_config()
    a = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    b = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(1))
    assert not np.array_equal(a.z_true, b.z_true)
    assert a.truth_id != b.truth_id


def test_truth_shapes_are_consistent() -> None:
    cfg = make_config()
    truth = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    n_species = len(truth.species_ids)
    assert truth.z_true.shape == (n_species, truth.n_support_sites)
    assert truth.psi_true.shape == (n_species, truth.n_support_sites)
    assert len(truth.call_site_id) == len(truth.calls)
    assert np.all(truth.call_site_id >= 0)
    assert np.all(truth.call_site_id < truth.n_support_sites)


def test_sources_are_attributed_to_support_cells() -> None:
    cfg = make_config()
    truth = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    assert np.all(truth.sources.site_id >= 0)
    assert np.all(truth.sources.site_id < truth.n_support_sites)
    # One caller per occupied (guild, site) pair.
    assert len(truth.sources.source_id) == int(truth.z_true.sum())


def test_truth_arrays_are_read_only() -> None:
    cfg = make_config()
    truth = build_latent_truth(cfg, SeedManager(cfg.simulation.master_seed).replication(0))
    for array in (truth.z_true, truth.psi_true, truth.calls.t_s, truth.sources.x_m):
        with pytest.raises(ValueError):
            array[0] = 0


def test_disturbance_cannot_mutate_the_shared_baseline() -> None:
    """Thinning must derive a new call set, never edit the truth in place."""
    from forest_acoustics.disturbance.suppression import apply_suppression

    cfg = make_config(
        disturbance={
            "enabled": True,
            "behavioral_suppression": True,
            # The default amplitude is 0.0, for which `apply_suppression` is a
            # documented identity; force real thinning so the copy-on-write
            # property is actually exercised.
            "suppression_amplitude": 0.9,
            "radius_m": 400.0,
            "vertical_scale_m": 100.0,
        }
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(0)
    truth = build_latent_truth(cfg, sm)
    before = truth.calls.t_s.copy()

    disturbed = apply_suppression(
        truth.calls,
        platform_x_m=200.0,
        platform_y_m=200.0,
        platform_z_m=5.0,
        arrival_time_s=0.0,
        cfg=cfg.disturbance,
        gen=sm.stream("platform/uav/disturbance"),
    )

    assert disturbed is not truth.calls
    assert len(disturbed) < len(truth.calls), "expected some calls to be suppressed"
    assert np.array_equal(truth.calls.t_s, before)


def test_movement_is_applied_once_in_the_truth() -> None:
    """Drift belongs to the truth, so all platforms see the same moved animals."""
    still = build_latent_truth(
        make_config(community={"movement_speed_m_per_day": 0.0}),
        SeedManager(4321).replication(0),
    )
    moving = build_latent_truth(
        make_config(community={"movement_speed_m_per_day": 800.0}),
        SeedManager(4321).replication(0),
    )
    assert len(still.calls) == len(moving.calls)
    assert not np.array_equal(still.calls.x_m, moving.calls.x_m)

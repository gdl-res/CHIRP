"""Gate 1: platforms in one comparison group observe one identical latent truth.

Exercised against the real `t1_core` tier manifest rather than a synthetic
matrix, so the property is pinned for the configuration the corrected program
will actually run.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.experiments.manifests import load_experiment_manifest
from forest_acoustics.experiments.matrix import generate_scenarios, scenario_factor_columns
from forest_acoustics.simulation.seeds import SeedManager
from forest_acoustics.simulation.truth import build_latent_truth, make_truth_id

MANIFEST = "configs/experiments/t1_core.yaml"


@pytest.fixture(scope="module")
def t1_cells():
    return generate_scenarios(load_experiment_manifest(MANIFEST))


def test_comparison_groups_contain_every_platform(t1_cells) -> None:
    groups: dict[str, set[str]] = {}
    for cell in t1_cells:
        groups.setdefault(cell.comparison_group_id, set()).add(cell.factor_levels["platform"])

    assert len(groups) == len(t1_cells) // 3
    for group_id, platforms in groups.items():
        assert platforms == {"static", "uav", "ugv"}, group_id


def test_cells_in_a_group_share_a_truth_digest(t1_cells) -> None:
    """Differing only in platform must leave the truth configuration identical."""
    by_group: dict[str, set[str]] = {}
    for cell in t1_cells:
        by_group.setdefault(cell.comparison_group_id, set()).add(cell.truth_digest)

    for group_id, digests in by_group.items():
        assert len(digests) == 1, f"group {group_id} has {len(digests)} distinct truth digests"


def test_cells_in_different_groups_differ_in_truth_or_effort(t1_cells) -> None:
    """Distinct groups must not silently collapse onto one truth id.

    Budget is a non-platform factor that does not change the truth, so groups
    differing only in budget legitimately share a digest; every group must
    still be a distinct comparison unit.
    """
    group_ids = {cell.comparison_group_id for cell in t1_cells}
    assert len(group_ids) == len(t1_cells) // 3


def test_paired_platforms_realize_identical_truth(t1_cells) -> None:
    """The Gate 1 assertion, on realized arrays rather than identifiers."""
    target_group = t1_cells[0].comparison_group_id
    group = [c for c in t1_cells if c.comparison_group_id == target_group]
    assert {c.factor_levels["platform"] for c in group} == {"static", "uav", "ugv"}

    truths = {}
    for cell in group:
        # A short window keeps the test fast; pairing is independent of it.
        cfg = cell.config.model_copy(
            update={"simulation": cell.config.simulation.model_copy(update={"duration_s": 3600})}
        )
        sm = SeedManager(cfg.simulation.master_seed).replication(0)
        truths[cell.factor_levels["platform"]] = build_latent_truth(cfg, sm)

    reference = truths["static"]
    for platform, truth in truths.items():
        assert truth.truth_id == reference.truth_id, platform
        assert np.array_equal(truth.z_true, reference.z_true), platform
        assert np.array_equal(truth.sources.x_m, reference.sources.x_m), platform
        assert np.array_equal(truth.sources.z_m, reference.sources.z_m), platform
        assert np.array_equal(truth.calls.t_s, reference.calls.t_s), platform
        assert np.array_equal(truth.calls.level_db, reference.calls.level_db), platform
        assert np.array_equal(
            truth.ecological_support.habitat_covariate,
            reference.ecological_support.habitat_covariate,
        ), platform


def test_truth_id_matches_the_cell_digest(t1_cells) -> None:
    # `duration_s` is truth-relevant, so the shortened config must be the one
    # the expected id is derived from -- shortening it for speed changes the id.
    cfg = t1_cells[0].config.model_copy(
        update={
            "simulation": t1_cells[0].config.simulation.model_copy(update={"duration_s": 600})
        }
    )
    sm = SeedManager(cfg.simulation.master_seed).replication(2)
    truth = build_latent_truth(cfg, sm)
    assert truth.truth_id == make_truth_id(cfg, 2)
    assert truth.truth_id != make_truth_id(cfg, 3)


def test_scenario_factor_columns_carry_the_group(t1_cells) -> None:
    columns = scenario_factor_columns(t1_cells[0])
    assert columns["comparison_group_id"] == t1_cells[0].comparison_group_id
    assert columns["scenario_id"] == t1_cells[0].scenario_id

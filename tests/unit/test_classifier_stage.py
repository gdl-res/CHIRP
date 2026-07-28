"""Unit tests for the Milestone-8 config-gated classifier stage
(`forest_acoustics.sensors.classifier.apply_classifier`).

CLAUDE.md Priority 5 "classifier error" / math-model doc §9.6: an
automated-classification stage that survey modules apply, per site/occasion,
to already acoustically-*detected* calls, defaulting to a perfect classifier
(``classifier_cfg is None`` or ``mode == "perfect"``) that must reproduce
pre-Milestone-8 behavior exactly, including **no RNG draw** on the injected
generator.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config.models import ClassifierCfg
from forest_acoustics.sensors.classifier import apply_classifier

# ---------------------------------------------------------------------------
# Perfect / None path: classified == true species where detected, -1
# elsewhere, and NO draw on `gen`.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("classifier_cfg", [None, ClassifierCfg(mode="perfect")])
def test_perfect_path_labels(classifier_cfg: ClassifierCfg | None) -> None:
    species_index = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    detected = np.array([True, False, True, True, False])
    gen = np.random.default_rng(0)

    classified = apply_classifier(species_index, detected, classifier_cfg, n_species=3, gen=gen)

    expected = np.array([0, -1, 2, 1, -1], dtype=np.int64)
    assert np.array_equal(classified, expected)


@pytest.mark.parametrize("classifier_cfg", [None, ClassifierCfg(mode="perfect")])
def test_perfect_path_consumes_no_rng(classifier_cfg: ClassifierCfg | None) -> None:
    species_index = np.array([0, 1, 2, 1, 0, 2, 1, 0], dtype=np.int64)
    detected = np.array([True, False, True, True, False, True, True, True])

    gen_used = np.random.default_rng(12345)
    gen_reference = np.random.default_rng(12345)

    apply_classifier(species_index, detected, classifier_cfg, n_species=3, gen=gen_used)

    # If `apply_classifier` drew anything from `gen_used`, its next draw
    # would diverge from an untouched generator seeded identically.
    assert gen_used.random() == gen_reference.random()


def test_perfect_path_all_undetected() -> None:
    species_index = np.array([0, 1, 2], dtype=np.int64)
    detected = np.array([False, False, False])
    gen = np.random.default_rng(1)

    classified = apply_classifier(species_index, detected, None, n_species=3, gen=gen)
    assert np.array_equal(classified, np.array([-1, -1, -1], dtype=np.int64))


def test_perfect_path_empty_input() -> None:
    species_index = np.empty(0, dtype=np.int64)
    detected = np.empty(0, dtype=bool)
    gen = np.random.default_rng(1)

    classified = apply_classifier(species_index, detected, None, n_species=3, gen=gen)
    assert classified.shape == (0,)
    assert classified.dtype == np.int64


# ---------------------------------------------------------------------------
# Imperfect path: recall drops calls, confusion relabels.
# ---------------------------------------------------------------------------


def test_imperfect_undetected_always_minus_one() -> None:
    n = 2000
    gen = np.random.default_rng(7)
    species_index = gen.integers(0, 4, size=n).astype(np.int64)
    detected = np.zeros(n, dtype=bool)
    detected[::3] = True  # ~1/3 detected

    cfg = ClassifierCfg(mode="imperfect", recall=0.5, confusion=0.3)
    classified = apply_classifier(species_index, detected, cfg, n_species=4, gen=gen)

    assert np.all(classified[~detected] == -1)


def test_imperfect_recall_drops_expected_fraction() -> None:
    n = 200_000
    gen = np.random.default_rng(42)
    species_index = np.zeros(n, dtype=np.int64)
    detected = np.ones(n, dtype=bool)

    recall = 0.7
    cfg = ClassifierCfg(mode="imperfect", recall=recall, confusion=0.0)
    classified = apply_classifier(species_index, detected, cfg, n_species=2, gen=gen)

    retained_fraction = np.count_nonzero(classified >= 0) / n
    assert retained_fraction == pytest.approx(recall, abs=0.01)
    # With confusion == 0.0, every retained call keeps its true label.
    assert np.all(classified[classified >= 0] == 0)


def test_imperfect_confusion_relabels_expected_fraction() -> None:
    n = 200_000
    gen = np.random.default_rng(99)
    species_index = np.zeros(n, dtype=np.int64)
    detected = np.ones(n, dtype=bool)

    confusion = 0.25
    cfg = ClassifierCfg(mode="imperfect", recall=1.0, confusion=confusion)
    n_species = 5
    classified = apply_classifier(species_index, detected, cfg, n_species=n_species, gen=gen)

    # recall == 1.0 => every call retained (label != -1).
    assert np.all(classified >= 0)

    relabeled_mask = classified != species_index
    relabeled_fraction = np.count_nonzero(relabeled_mask) / n
    assert relabeled_fraction == pytest.approx(confusion, abs=0.01)

    # Every relabel must land on a valid, *different* species.
    assert np.all(classified[relabeled_mask] != 0)
    assert np.all(classified[relabeled_mask] >= 0)
    assert np.all(classified[relabeled_mask] < n_species)

    # Relabels should be roughly uniform across the other n_species - 1
    # species (loose tolerance, this is a large sample).
    relabel_values = classified[relabeled_mask]
    counts = np.bincount(relabel_values, minlength=n_species)
    assert counts[0] == 0
    expected_each = relabel_values.size / (n_species - 1)
    for s in range(1, n_species):
        assert counts[s] == pytest.approx(expected_each, rel=0.15)


def test_imperfect_n_species_one_never_relabels() -> None:
    n = 5000
    gen = np.random.default_rng(3)
    species_index = np.zeros(n, dtype=np.int64)
    detected = np.ones(n, dtype=bool)

    cfg = ClassifierCfg(mode="imperfect", recall=1.0, confusion=1.0)
    classified = apply_classifier(species_index, detected, cfg, n_species=1, gen=gen)

    # No "different species" exists, so every retained call keeps label 0.
    assert np.all(classified == 0)


def test_imperfect_deterministic_given_seed() -> None:
    species_index = np.array([0, 1, 2, 1, 0, 2, 1, 0] * 50, dtype=np.int64)
    detected = np.array([True, False, True, True, False, True, True, True] * 50)
    cfg = ClassifierCfg(mode="imperfect", recall=0.6, confusion=0.4)

    gen_a = np.random.default_rng(555)
    gen_b = np.random.default_rng(555)

    classified_a = apply_classifier(species_index, detected, cfg, n_species=3, gen=gen_a)
    classified_b = apply_classifier(species_index, detected, cfg, n_species=3, gen=gen_b)

    assert np.array_equal(classified_a, classified_b)


def test_imperfect_no_negative_or_out_of_range_labels() -> None:
    n = 3000
    gen = np.random.default_rng(2024)
    species_index = gen.integers(0, 6, size=n).astype(np.int64)
    detected = gen.random(n) < 0.8

    cfg = ClassifierCfg(mode="imperfect", recall=0.5, confusion=0.5)
    classified = apply_classifier(species_index, detected, cfg, n_species=6, gen=gen)

    assert np.all(classified[detected] >= -1)
    assert np.all(classified[detected] < 6)
    assert np.all(classified[~detected] == -1)


# ---------------------------------------------------------------------------
# ClassifierCfg validation
# ---------------------------------------------------------------------------


def test_classifier_cfg_defaults_are_perfect() -> None:
    cfg = ClassifierCfg()
    assert cfg.mode == "perfect"
    assert cfg.recall == 1.0
    assert cfg.confusion == 0.0


def test_classifier_cfg_rejects_out_of_range_recall() -> None:
    with pytest.raises(ValueError):
        ClassifierCfg(recall=1.5)
    with pytest.raises(ValueError):
        ClassifierCfg(recall=-0.1)


def test_classifier_cfg_rejects_out_of_range_confusion() -> None:
    with pytest.raises(ValueError):
        ClassifierCfg(confusion=1.5)
    with pytest.raises(ValueError):
        ClassifierCfg(confusion=-0.1)


def test_classifier_cfg_rejects_unknown_field() -> None:
    with pytest.raises(ValueError):
        ClassifierCfg(unknown_field=1.0)  # type: ignore[call-arg]

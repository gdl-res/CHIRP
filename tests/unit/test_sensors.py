"""Unit tests for `forest_acoustics.sensors`: microphone, platform-noise, and
classifier response models.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.config import SensorCfg
from forest_acoustics.sensors import (
    PLATFORM_NOISE_DB,
    ConfusionMatrixClassifier,
    PerfectClassifier,
    array_gain_db,
    effective_noise_db,
    in_passband,
    platform_noise_db,
)


def _sensor_cfg(**overrides: float | int | str) -> SensorCfg:
    kwargs: dict = dict(
        id="test",
        self_noise_db=15.0,
        sensitivity_db=0.0,
        passband_low_hz=100.0,
        passband_high_hz=10000.0,
        mounting_height_m=1.5,
        array_size=1,
        array_gain_db=0.0,
    )
    kwargs.update(overrides)
    return SensorCfg(**kwargs)


# ---------------------------------------------------------------------------
# microphone.py
# ---------------------------------------------------------------------------


def test_in_passband_bounds_inclusive() -> None:
    sensor = _sensor_cfg(passband_low_hz=100.0, passband_high_hz=1000.0)
    freq = np.array([50.0, 100.0, 500.0, 1000.0, 1500.0])
    result = in_passband(freq, sensor)
    assert np.array_equal(result, [False, True, True, True, False])


def test_in_passband_scalar() -> None:
    sensor = _sensor_cfg(passband_low_hz=100.0, passband_high_hz=1000.0)
    assert bool(in_passband(500.0, sensor))
    assert not bool(in_passband(50.0, sensor))


def test_effective_noise_db_ge_max_of_ambient_and_self_noise() -> None:
    sensor = _sensor_cfg(self_noise_db=20.0)
    for ambient_db in (0.0, 10.0, 20.0, 30.0, 50.0):
        combined = float(effective_noise_db(sensor, ambient_db))
        assert combined >= max(ambient_db, sensor.self_noise_db) - 1e-9


def test_effective_noise_db_vectorized() -> None:
    sensor = _sensor_cfg(self_noise_db=20.0)
    ambient = np.array([0.0, 20.0, 40.0])
    combined = effective_noise_db(sensor, ambient)
    assert combined.shape == (3,)
    assert np.all(combined >= np.maximum(ambient, sensor.self_noise_db) - 1e-9)


def test_effective_noise_db_neg_inf_ambient_is_self_noise() -> None:
    sensor = _sensor_cfg(self_noise_db=18.0)
    combined = float(effective_noise_db(sensor, float("-inf")))
    assert combined == pytest.approx(18.0)


def test_array_gain_db_zero_when_array_size_one() -> None:
    sensor = _sensor_cfg(array_size=1, array_gain_db=6.0)
    assert array_gain_db(sensor) == 0.0


def test_array_gain_db_applied_when_array_size_greater_than_one() -> None:
    sensor = _sensor_cfg(array_size=4, array_gain_db=6.0)
    assert array_gain_db(sensor) == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# platform_noise.py
# ---------------------------------------------------------------------------


def test_platform_noise_db_static_is_neg_inf() -> None:
    assert platform_noise_db("static") == float("-inf")
    assert PLATFORM_NOISE_DB["static"] == float("-inf")


def test_platform_noise_db_known_modes_are_finite_placeholders() -> None:
    for mode in ("uav_hover", "uav_transit", "uav_landed", "ugv_transit", "ugv_stationary"):
        value = platform_noise_db(mode)
        assert np.isfinite(value)


def test_platform_noise_db_unknown_mode_raises() -> None:
    with pytest.raises(ValueError):
        platform_noise_db("not_a_real_mode")


# ---------------------------------------------------------------------------
# classifier.py
# ---------------------------------------------------------------------------


def test_perfect_classifier_labels_detected_and_minus_one_for_undetected() -> None:
    clf = PerfectClassifier()
    species_index = np.array([0, 1, 2, 3])
    detected = np.array([True, False, True, False])
    label, confidence = clf.classify(species_index, detected)
    assert np.array_equal(label, [0, -1, 2, -1])
    assert np.array_equal(confidence, [1.0, 0.0, 1.0, 0.0])


def test_perfect_classifier_all_undetected() -> None:
    clf = PerfectClassifier()
    species_index = np.array([0, 1])
    detected = np.array([False, False])
    label, confidence = clf.classify(species_index, detected)
    assert np.all(label == -1)
    assert np.all(confidence == 0.0)


def test_confusion_matrix_classifier_perfect_recall_identity_confusion() -> None:
    # Identity confusion + recall == 1 should behave like PerfectClassifier.
    recall = np.array([1.0, 1.0])
    confusion = np.eye(2)
    clf = ConfusionMatrixClassifier(recall, confusion)
    species_index = np.array([0, 1, 0, 1])
    detected = np.array([True, True, False, True])
    gen = np.random.default_rng(0)
    label, confidence = clf.classify(species_index, detected, gen)
    assert np.array_equal(label, [0, 1, -1, 1])
    assert np.array_equal(confidence[detected], [1.0, 1.0, 1.0])
    assert label[~detected][0] == -1


def test_confusion_matrix_classifier_respects_recall_in_aggregate() -> None:
    recall = np.array([0.3])
    confusion = np.array([[1.0]])
    clf = ConfusionMatrixClassifier(recall, confusion)
    n = 20000
    species_index = np.zeros(n, dtype=np.int64)
    detected = np.ones(n, dtype=bool)
    gen = np.random.default_rng(123)
    label, _confidence = clf.classify(species_index, detected, gen)
    empirical_recall = float(np.mean(label != -1))
    assert empirical_recall == pytest.approx(0.3, abs=0.02)


def test_confusion_matrix_classifier_respects_confusion_in_aggregate() -> None:
    recall = np.array([1.0, 1.0])
    # Species 0 is confused with species 1 60% of the time.
    confusion = np.array([[0.4, 0.6], [0.1, 0.9]])
    clf = ConfusionMatrixClassifier(recall, confusion)
    n = 20000
    species_index = np.zeros(n, dtype=np.int64)
    detected = np.ones(n, dtype=bool)
    gen = np.random.default_rng(7)
    label, _confidence = clf.classify(species_index, detected, gen)
    empirical_p1 = float(np.mean(label == 1))
    assert empirical_p1 == pytest.approx(0.6, abs=0.02)


def test_confusion_matrix_classifier_rejects_non_row_stochastic() -> None:
    with pytest.raises(ValueError):
        ConfusionMatrixClassifier(np.array([1.0, 1.0]), np.array([[0.5, 0.4], [0.1, 0.9]]))


def test_confusion_matrix_classifier_rejects_mismatched_recall_shape() -> None:
    with pytest.raises(ValueError):
        ConfusionMatrixClassifier(np.array([1.0, 1.0, 1.0]), np.eye(2))


def test_confusion_matrix_classifier_rejects_non_square_confusion() -> None:
    with pytest.raises(ValueError):
        ConfusionMatrixClassifier(np.array([1.0]), np.array([[0.5, 0.5]]))


def test_confusion_matrix_classifier_rejects_out_of_range_recall() -> None:
    with pytest.raises(ValueError):
        ConfusionMatrixClassifier(np.array([1.5]), np.array([[1.0]]))

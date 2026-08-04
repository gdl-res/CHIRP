"""Per-stratum guild metrics and the localization proxy rename (WP6).

Corrective plan sections 4.6 and 4.10: vertical conclusions must rest on
absolute, recall-based, per-stratum outcomes rather than on the `inf`-prone
canopy/ground ratio, and the localization number must be named for what it is.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.metrics.localization import (
    localization_capability_proxy_sum_count,
    localization_error_sum_count,
)
from forest_acoustics.simulation.history import STRATUM_NAMES, stratum_index

EDGES_M = (2.0, 10.0, 25.0)


@pytest.mark.parametrize(
    ("height_m", "expected"),
    [
        (0.0, 0),  # ground
        (1.9, 0),
        (2.0, 1),  # understory
        (9.9, 1),
        (10.0, 2),  # mid canopy
        (24.9, 2),
        (25.0, 3),  # high canopy
        (60.0, 3),
    ],
)
def test_stratum_binning_is_exact_at_the_edges(height_m: float, expected: int) -> None:
    assert int(stratum_index(np.array([height_m]), EDGES_M)[0]) == expected


def test_stratum_names_cover_every_bin() -> None:
    assert len(STRATUM_NAMES) == len(EDGES_M) + 1


def test_localization_proxy_shrinks_with_array_size() -> None:
    """The array advantage is built into the definition -- which is the point.

    This test documents the assumption rather than validating a physical model;
    see `forest_acoustics.metrics.localization`.
    """
    call_x = np.array([100.0, 200.0])
    call_y = np.array([0.0, 0.0])
    detected = np.array([True, True])

    single, n1 = localization_capability_proxy_sum_count(
        call_x, call_y, detected, 0.0, 0.0, array_size=1
    )
    array, n4 = localization_capability_proxy_sum_count(
        call_x, call_y, detected, 0.0, 0.0, array_size=4
    )
    assert n1 == n4 == 2
    assert array == pytest.approx(single / 4.0)


def test_localization_proxy_is_the_source_receiver_distance_for_one_mic() -> None:
    total, count = localization_capability_proxy_sum_count(
        np.array([30.0]), np.array([40.0]), np.array([True]), 0.0, 0.0, array_size=1
    )
    assert count == 1
    assert total == pytest.approx(50.0)


def test_localization_proxy_ignores_undetected_calls() -> None:
    total, count = localization_capability_proxy_sum_count(
        np.array([100.0, 200.0]),
        np.array([0.0, 0.0]),
        np.array([True, False]),
        0.0,
        0.0,
        array_size=1,
    )
    assert count == 1
    assert total == pytest.approx(100.0)


def test_no_detections_contribute_nothing() -> None:
    assert localization_capability_proxy_sum_count(
        np.array([1.0]), np.array([1.0]), np.array([False]), 0.0, 0.0, 1
    ) == (0.0, 0)


def test_legacy_localization_name_warns_but_agrees() -> None:
    """The alias keeps the frozen legacy column working, loudly."""
    args = (np.array([30.0]), np.array([40.0]), np.array([True]), 0.0, 0.0, 1)
    with pytest.warns(DeprecationWarning, match="capability proxy"):
        legacy = localization_error_sum_count(*args)
    assert legacy == localization_capability_proxy_sum_count(*args)

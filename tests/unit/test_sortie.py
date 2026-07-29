"""Unit tests for the repeated-sortie scheduler
(:mod:`forest_acoustics.simulation.sortie`)."""

from __future__ import annotations

import pytest

from forest_acoustics.simulation.sortie import (
    n_sorties_in_window,
    sortie_launch_times_s,
)


def test_single_sortie_when_window_barely_fits_one_mission() -> None:
    # available (window - offset) <= mission_active => exactly one sortie.
    assert n_sorties_in_window(3600.0, 900.0, 3600.0) == 1
    assert n_sorties_in_window(3600.0, 900.0, 4000.0, launch_offset_s=500.0) == 1


def test_sortie_count_packs_mission_plus_turnaround() -> None:
    # period = 1000 + 200 = 1200; window 6000 from t=0.
    # k-th active span completes by: (k-1)*1200 + 1000 <= 6000 -> k <= 5.16 -> 5.
    assert n_sorties_in_window(1000.0, 200.0, 6000.0) == 5


def test_more_time_gives_at_least_as_many_sorties() -> None:
    base = n_sorties_in_window(1000.0, 200.0, 6000.0)
    more = n_sorties_in_window(1000.0, 200.0, 12000.0)
    assert more >= base


def test_launch_offset_reduces_available_window() -> None:
    no_offset = n_sorties_in_window(1000.0, 200.0, 12000.0)
    offset = n_sorties_in_window(1000.0, 200.0, 12000.0, launch_offset_s=6000.0)
    assert offset <= no_offset
    assert offset >= 1


def test_max_sorties_caps_count() -> None:
    # A huge window would allow many sorties; the cap binds.
    capped = n_sorties_in_window(100.0, 0.0, 10_000_000.0, max_sorties=7)
    assert capped == 7


def test_zero_mission_active_yields_single_empty_sortie() -> None:
    # Nothing visited => one (empty) sortie, never an unbounded count.
    assert n_sorties_in_window(0.0, 900.0, 86400.0) == 1
    assert n_sorties_in_window(-5.0, 900.0, 86400.0) == 1


def test_max_sorties_must_be_positive() -> None:
    with pytest.raises(ValueError):
        n_sorties_in_window(1000.0, 100.0, 6000.0, max_sorties=0)


def test_launch_times_are_period_spaced() -> None:
    times = sortie_launch_times_s(3, 1000.0, 200.0, launch_offset_s=500.0)
    assert times == [500.0, 1700.0, 2900.0]


def test_launch_times_length_matches_count() -> None:
    n = n_sorties_in_window(1000.0, 200.0, 6000.0)
    times = sortie_launch_times_s(n, 1000.0, 200.0)
    assert len(times) == n

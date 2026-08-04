"""Limiting behaviour of the path-integrated vegetation model (WP7, Gate 6).

Corrective plan section 14.3. The point of a second propagation *formulation*
(as opposed to another coefficient setting) is to test whether platform
rankings survive a structural change, so the new model has to be right in the
cases where the answer is known independently.
"""

from __future__ import annotations

import numpy as np
import pytest

from forest_acoustics.acoustics.attenuation import (
    path_mean_canopy_cover,
    path_sample_count,
    vegetation_loss_db,
)


def uniform_cover(value: float):
    """A homogeneous cover field."""

    def cover_at(x_m, y_m):
        return np.full(np.shape(x_m), value, dtype=float)

    return cover_at


def gradient_cover(x_m, y_m):
    """Cover rising linearly from 0 at x=0 to 1 at x=1000."""
    return np.clip(np.asarray(x_m, dtype=float) / 1000.0, 0.0, 1.0)


def half_dense_cover(x_m, y_m):
    """Bare for x < 500, fully vegetated beyond."""
    return (np.asarray(x_m, dtype=float) >= 500.0).astype(float)


def test_zero_vegetation_gives_zero_vegetation_loss() -> None:
    cover = path_mean_canopy_cover(
        uniform_cover(0.0),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1000.0]),
        np.array([0.0]),
        n_samples=16,
    )
    assert vegetation_loss_db(1000.0, 0.01, cover) == pytest.approx(0.0)


def test_homogeneous_landscape_agrees_with_the_midpoint_model() -> None:
    """The two formulations must coincide where the midpoint model is exact."""
    x1, y1 = np.array([0.0]), np.array([0.0])
    x2, y2 = np.array([800.0]), np.array([600.0])

    integrated = path_mean_canopy_cover(
        uniform_cover(0.65), x1, y1, x2, y2, n_samples=32
    )
    midpoint = uniform_cover(0.65)((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    assert integrated == pytest.approx(midpoint)


def test_a_linear_gradient_also_agrees_with_the_midpoint() -> None:
    """The mean of a linear field along a segment is its midpoint value.

    A useful control: it shows the disagreement in the next test comes from the
    field's *structure*, not from a quadrature bias.
    """
    integrated = path_mean_canopy_cover(
        gradient_cover,
        np.array([0.0]),
        np.array([0.0]),
        np.array([1000.0]),
        np.array([0.0]),
        n_samples=101,
    )
    assert integrated == pytest.approx(0.5, abs=1e-9)


def test_the_models_disagree_on_a_structured_landscape() -> None:
    """The case the midpoint model gets wrong, and the reason for this work.

    A path from bare ground into dense forest crosses vegetation over half its
    length, but its midpoint sits exactly at the boundary. Sampling once there
    cannot represent what the sound actually travelled through.
    """
    x1, y1 = np.array([0.0]), np.array([0.0])
    x2, y2 = np.array([1000.0]), np.array([0.0])

    integrated = float(
        path_mean_canopy_cover(half_dense_cover, x1, y1, x2, y2, n_samples=201)[0]
    )
    midpoint = float(half_dense_cover((x1 + x2) / 2.0, (y1 + y2) / 2.0)[0])

    assert integrated == pytest.approx(0.5, abs=0.01)
    assert midpoint == 1.0
    assert abs(integrated - midpoint) > 0.4


def test_more_path_vegetation_never_reduces_loss() -> None:
    x1, y1 = np.array([0.0]), np.array([0.0])
    x2, y2 = np.array([1000.0]), np.array([0.0])

    losses = [
        float(
            vegetation_loss_db(
                1000.0,
                0.01,
                path_mean_canopy_cover(
                    uniform_cover(density), x1, y1, x2, y2, n_samples=16
                ),
            )[0]
        )
        for density in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert losses == sorted(losses)


def test_a_longer_vegetated_path_never_reduces_loss() -> None:
    cover_at = uniform_cover(0.8)
    losses = []
    for length_m in (100.0, 500.0, 1000.0, 2000.0):
        cover = path_mean_canopy_cover(
            cover_at,
            np.array([0.0]),
            np.array([0.0]),
            np.array([length_m]),
            np.array([0.0]),
            n_samples=16,
        )
        losses.append(float(vegetation_loss_db(length_m, 0.01, cover)[0]))
    assert losses == sorted(losses)


def test_loss_is_never_negative() -> None:
    cover = path_mean_canopy_cover(
        gradient_cover,
        np.array([0.0, 500.0]),
        np.array([0.0, 0.0]),
        np.array([1000.0, 900.0]),
        np.array([0.0, 300.0]),
        n_samples=16,
    )
    assert np.all(vegetation_loss_db(np.array([1000.0, 500.0]), 0.01, cover) >= 0.0)


def test_the_estimate_converges_as_resolution_is_refined() -> None:
    """Successive refinements must approach a limit, not wander."""
    x1, y1 = np.array([0.0]), np.array([0.0])
    x2, y2 = np.array([1000.0]), np.array([0.0])

    estimates = [
        float(path_mean_canopy_cover(half_dense_cover, x1, y1, x2, y2, n_samples=k)[0])
        for k in (9, 33, 129, 513, 2049)
    ]
    errors = [abs(value - 0.5) for value in estimates]
    assert errors[-1] < 0.01
    assert errors[-1] <= errors[0]


def test_sample_count_scales_with_path_length_and_spacing() -> None:
    assert path_sample_count(1000.0, 25.0, 1000) == 41
    assert path_sample_count(1000.0, 100.0, 1000) == 11
    # Finer spacing never asks for fewer samples.
    assert path_sample_count(1000.0, 10.0, 1000) >= path_sample_count(1000.0, 50.0, 1000)


def test_sample_count_respects_its_bounds() -> None:
    assert path_sample_count(1e9, 1.0, max_samples=64) == 64
    assert path_sample_count(0.0, 25.0, 64) == 2
    assert path_sample_count(float("nan"), 25.0, 64) == 2


def test_a_degenerate_path_samples_its_own_location() -> None:
    """Source and receiver at the same point: cover is that point's cover."""
    cover = path_mean_canopy_cover(
        gradient_cover,
        np.array([300.0]),
        np.array([0.0]),
        np.array([300.0]),
        np.array([0.0]),
        n_samples=8,
    )
    assert cover == pytest.approx(0.3)

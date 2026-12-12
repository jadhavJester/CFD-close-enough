"""Tests for visualizations.py — field-to-heatmap surface conversion."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest

import visualizations

pygame = pytest.importorskip("pygame")

from visualizations import add_obstacle_to_surface, field_to_surface


@pytest.fixture(scope="module", autouse=True)
def _pygame_init():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def test_surface_size_matches_field():
    field = np.random.default_rng(0).random((20, 40))  # (ny, nx)
    surf = field_to_surface(field)
    assert surf is not None
    assert surf.get_size() == (40, 20)  # pygame surfaces are (width, height)


def test_constant_field_does_not_divide_by_zero():
    surf = field_to_surface(np.full((10, 10), 3.5))
    assert surf is not None
    assert surf.get_size() == (10, 10)


def test_grayscale_fallback_matches_normalised_values():
    field = np.array([[0.0, 1.0], [0.5, 0.25]])
    surf = field_to_surface(field, vmin=0.0, vmax=1.0, cmap="gray")
    px = pygame.surfarray.array3d(surf)  # (nx, ny, 3)
    assert px[1, 0, 0] == 255  # field max maps to white
    assert px[0, 0, 0] == 0    # field min maps to black


def test_add_obstacle_paints_masked_cells():
    surf = field_to_surface(np.zeros((10, 10)), cmap="gray")
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:4, 5:7] = True
    out = add_obstacle_to_surface(surf, mask, color=(100, 100, 100))
    px = pygame.surfarray.array3d(out)
    assert (px[5, 2] == [100, 100, 100]).all()
    assert (px[0, 0] == [0, 0, 0]).all()


def test_add_obstacle_handles_none_surface():
    assert add_obstacle_to_surface(None, np.zeros((2, 2), dtype=bool)) is None


def test_field_to_surface_without_pygame_returns_none(monkeypatch):
    # The pygame-missing branch: with the import flag off, the converter
    # returns None instead of touching pygame at all.
    monkeypatch.setattr(visualizations, "PYGAME_AVAILABLE", False)
    assert field_to_surface(np.zeros((4, 4))) is None


def test_field_to_surface_rejects_invalid_field_and_range():
    # Empty/1D fields used to die inside numpy with cryptic errors, a
    # NaN field cast to garbage pixels, and an inverted range silently
    # clipped everything to the low end of the colormap.
    with pytest.raises(ValueError, match="non-empty 2D"):
        field_to_surface(np.zeros((0, 0)))
    with pytest.raises(ValueError, match="non-empty 2D"):
        field_to_surface(np.zeros(10))
    with pytest.raises(ValueError, match="only finite"):
        field_to_surface(np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="vmin must be finite"):
        field_to_surface(np.zeros((4, 4)), vmin=1.0, vmax=0.0)
    with pytest.raises(ValueError, match="vmin must be finite"):
        field_to_surface(np.zeros((4, 4)), vmin=0.0, vmax=float("inf"))


def test_add_obstacle_rejects_mismatched_mask():
    surf = field_to_surface(np.zeros((10, 20)))  # (ny, nx) -> 20x10 surface
    with pytest.raises(ValueError, match="does not match surface size"):
        add_obstacle_to_surface(surf, np.zeros((5, 5), dtype=bool))
    # The transposed shape is wrong too: mask must be (ny, nx).
    with pytest.raises(ValueError, match="does not match surface size"):
        add_obstacle_to_surface(surf, np.zeros((20, 10), dtype=bool))

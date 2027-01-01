"""Tests for main.py — number-key airfoil presets."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

pytest.importorskip("pygame")

from main import brush_cells, inlet_velocity, preset_airfoil_for_key


def test_naca_presets_unchanged():
    assert preset_airfoil_for_key("1") == "NACA0012"
    assert preset_airfoil_for_key("2") == "NACA2412"
    assert preset_airfoil_for_key("3") == "NACA4415"


def test_kfm_presets_select_stepped_airfoils():
    # KFM-1..4 were advertised in the README and handled by apply_airfoil,
    # but no key could ever select them.
    assert preset_airfoil_for_key("4") == "KFM1"
    assert preset_airfoil_for_key("5") == "KFM2"
    assert preset_airfoil_for_key("6") == "KFM3"
    assert preset_airfoil_for_key("7") == "KFM4"


def test_other_keys_have_no_preset():
    assert preset_airfoil_for_key("q") is None
    assert preset_airfoil_for_key("0") is None
    assert preset_airfoil_for_key("8") is None
    assert preset_airfoil_for_key("") is None


def test_brush_cells_form_a_symmetric_disc():
    # The old inline range stopped at gy + brush_size / gx + brush_size
    # (exclusive), so the disc's bottom row and right column were never
    # painted: rows/cols ran 7..12 around centre 10 instead of 7..13.
    cells = brush_cells(10, 10, 120, 300, brush_size=3)
    assert sorted({i for i, _ in cells}) == list(range(7, 14))
    assert sorted({j for _, j in cells}) == list(range(7, 14))
    assert (13, 10) in cells and (10, 13) in cells
    assert len(cells) == 29


def test_inlet_velocity_scaling_and_caps():
    # Default app speeds (20 wind + 100 aircraft) map to 0.12; the
    # apply_airfoil ordering relies on this being set before reset()
    # so the initial field matches the inlet column.
    assert inlet_velocity(120.0) == pytest.approx(0.12)
    assert inlet_velocity(150.0) == pytest.approx(0.15)
    assert inlet_velocity(0.0) == 0.01       # floor
    assert inlet_velocity(10_000.0) == 0.25  # stability cap
    # NaN used to slip through min/max and silently return the floor;
    # inf silently hit the cap. Both are broken callers, not speeds.
    for bad_speed in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="total_speed must be finite"):
            inlet_velocity(bad_speed)
    # A negative speed is a broken caller too (wind + aircraft speed is
    # a magnitude) and used to silently return the floor; a bool read
    # as 1 m/s and a string died in math.isfinite with a TypeError.
    with pytest.raises(ValueError, match="total_speed must not be negative"):
        inlet_velocity(-500.0)
    for bad_speed in (True, "120", None):
        with pytest.raises(ValueError, match="total_speed must be a real"):
            inlet_velocity(bad_speed)


def test_brush_cells_clip_to_grid_edges():
    cells = brush_cells(0, 0, 120, 300, brush_size=3)
    assert cells
    assert all(0 <= i < 120 and 0 <= j < 300 for i, j in cells)
    assert (0, 3) in cells and (3, 0) in cells


def test_brush_cells_rejects_invalid_size():
    # A negative size silently painted nothing; a float size died in
    # range() with a cryptic TypeError. Size 0 is one cell.
    assert brush_cells(5, 5, 120, 300, brush_size=0) == [(5, 5)]
    for bad_size in (-1, 2.5, True):
        with pytest.raises(ValueError, match="brush_size must be"):
            brush_cells(5, 5, 120, 300, brush_size=bad_size)


def test_brush_cells_rejects_invalid_centre_and_grid():
    # A float centre died inside range() with a cryptic TypeError, a
    # bool centre silently painted around row/column 1, and a
    # non-positive grid size silently painted nothing.
    for bad_centre in ((5.5, 5), (5, 5.5), (True, 5), (5, False)):
        with pytest.raises(ValueError, match="must be an integer"):
            brush_cells(*bad_centre, 120, 300)
    for bad_grid in ((0, 300), (120, 0), (-120, 300), (120, -300)):
        with pytest.raises(ValueError, match="grid size must be positive"):
            brush_cells(5, 5, *bad_grid)
    # An off-grid centre still clips to the grid instead of raising.
    cells = brush_cells(-2, 305, 120, 300, brush_size=3)
    assert all(0 <= i < 120 and 0 <= j < 300 for i, j in cells)

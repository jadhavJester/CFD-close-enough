"""Tests for geometry.py — the 3D NACA airfoil mesh generator.

pyvista is an optional dependency (only geometry.py needs it), so these
tests are skipped when it is not installed, following the same pattern as
the visualization tests. CI installs pyvista so they run there.
"""

import numpy as np
import pytest

pytest.importorskip("pyvista")

from geometry import generate_naca_airfoil


def test_invalid_naca_length_raises():
    with pytest.raises(ValueError, match="exactly 4 digits"):
        generate_naca_airfoil("012", 0.0)
    with pytest.raises(ValueError, match="exactly 4 digits"):
        generate_naca_airfoil("00122", 0.0)


def test_non_digit_naca_string_raises():
    # Non-digit 4-char strings used to fall through to int() and raise a
    # bare "invalid literal" ValueError instead of the clear message.
    with pytest.raises(ValueError, match="exactly 4 digits"):
        generate_naca_airfoil("00a2", 0.0)
    with pytest.raises(ValueError, match="exactly 4 digits"):
        generate_naca_airfoil("abcd", 0.0)
    # "²".isdigit() is True but int("²") raises; non-string labels died
    # in len(). Both get the clear message now.
    for bad_label in ("²412", None, 2412):
        with pytest.raises(ValueError, match="exactly 4 digits"):
            generate_naca_airfoil(bad_label, 0.0)


def test_too_few_points_raises():
    # Fewer than 3 points cannot close an airfoil outline: 0/1 used to
    # return a zero-volume mesh after VTK errors, and 2 a sliver triangle.
    for num_points in (0, 1, 2):
        with pytest.raises(ValueError, match="num_points must be at least 3"):
            generate_naca_airfoil("0012", 0.0, num_points=num_points)
    # The boundary itself is still a real (if coarse) closed outline.
    mesh = generate_naca_airfoil("0012", 0.0, num_points=3)
    assert mesh.volume > 0
    # Non-integer counts died inside np.linspace with a cryptic
    # TypeError; reject them with the same clear message.
    for num_points in (200.0, "200", True):
        with pytest.raises(ValueError, match="num_points must be an integer"):
            generate_naca_airfoil("0012", 0.0, num_points=num_points)


def test_nonpositive_chord_or_span_raises():
    # chord=0 used to return a zero-volume mesh, span=0 a flat one, and a
    # negative chord a silently inverted mesh with positive volume.
    with pytest.raises(ValueError, match="chord must be positive"):
        generate_naca_airfoil("0012", 0.0, chord=0.0)
    with pytest.raises(ValueError, match="chord must be positive"):
        generate_naca_airfoil("0012", 0.0, chord=-1.0)
    with pytest.raises(ValueError, match="span must be positive"):
        generate_naca_airfoil("0012", 0.0, span=0.0)
    with pytest.raises(ValueError, match="span must be positive"):
        generate_naca_airfoil("0012", 0.0, span=-0.5)


def test_cambered_naca_with_zero_position_raises():
    # Camber position 0 means the camber line is never applied (the
    # `p > 0` branch is skipped), so "4012" silently built the same
    # symmetric airfoil as "0012" despite the 4% camber digit.
    with pytest.raises(ValueError, match="camber position"):
        generate_naca_airfoil("4012", 0.0)
    with pytest.raises(ValueError, match="camber position"):
        generate_naca_airfoil("9012", 0.0)
    # Zero camber with position 0 is the symmetric case and still builds.
    mesh = generate_naca_airfoil("0012", 0.0, num_points=60)
    assert mesh.n_points > 0


def test_zero_thickness_naca_raises():
    # Thickness 00 used to build a zero-volume "mesh": the upper and
    # lower surfaces coincide, so the extrusion has no volume at all.
    # The 2D generator rejects it too (see test_airfoils.py).
    for naca_str in ("0000", "2400"):
        with pytest.raises(ValueError, match="thickness must be greater than zero"):
            generate_naca_airfoil(naca_str, 0.0)


def test_symmetric_airfoil_bounds_match_chord_and_span():
    # NACA 0012, chord 1, span 1: centred on the quarter-chord point,
    # half-thickness 0.06 each side, span centred on z = 0.
    mesh = generate_naca_airfoil("0012", 0.0, num_points=60)
    assert mesh.n_points > 0
    assert mesh.volume > 0
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    assert xmin == pytest.approx(-0.25)
    assert xmax == pytest.approx(0.75)
    assert ymin == pytest.approx(-0.06, abs=1e-3)
    assert ymax == pytest.approx(0.06, abs=1e-3)
    assert zmin == pytest.approx(-0.5)
    assert zmax == pytest.approx(0.5)


def test_chord_and_span_scale_the_mesh():
    mesh = generate_naca_airfoil("0012", 0.0, chord=2.0, span=0.5, num_points=60)
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    assert xmin == pytest.approx(-0.5)
    assert xmax == pytest.approx(1.5)
    assert ymin == pytest.approx(-0.12, abs=1e-3)
    assert ymax == pytest.approx(0.12, abs=1e-3)
    assert zmin == pytest.approx(-0.25)
    assert zmax == pytest.approx(0.25)


def test_angle_of_attack_preserves_volume():
    flat = generate_naca_airfoil("2412", 0.0, num_points=60)
    pitched = generate_naca_airfoil("2412", 10.0, num_points=60)
    assert pitched.volume == pytest.approx(flat.volume, rel=1e-2)
    # Pitching a cambered airfoil moves its y-extent asymmetrically.
    _, _, ymin, ymax, _, _ = pitched.bounds
    assert ymin < 0 < ymax
    assert abs(ymin) != pytest.approx(abs(ymax), rel=1e-2)


def test_nonfinite_geometry_inputs_raise():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="chord must be positive and finite"):
            generate_naca_airfoil("0012", 0.0, chord=bad)
        with pytest.raises(ValueError, match="span must be positive and finite"):
            generate_naca_airfoil("0012", 0.0, span=bad)
        with pytest.raises(ValueError, match="aoa_deg must be finite"):
            generate_naca_airfoil("0012", bad)

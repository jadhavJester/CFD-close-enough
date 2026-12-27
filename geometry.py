import math
from numbers import Integral

import numpy as np # type: ignore
import pyvista as pv # type: ignore

def generate_naca_airfoil(naca_str, aoa_deg, chord=1.0, span=1.0, num_points=200):
    """
    Generates a 3D extruded PyVista mesh of a NACA 4-digit airfoil.
    """
    # A non-string label died in len(), and a non-ASCII digit like "²"
    # passes str.isdigit() yet crashes int() below.
    if (
        not isinstance(naca_str, str)
        or len(naca_str) != 4
        or not (naca_str.isascii() and naca_str.isdigit())
    ):
        raise ValueError("NACA string must be exactly 4 digits")

    # Reject degenerate inputs up front: without this they slip through to
    # pyvista and come back as a zero-volume "mesh" (or, for a negative
    # chord, a silently inverted one) plus VTK errors on stderr.
    # A non-integer num_points (200.0, "200") slipped past the comparison
    # and died inside np.linspace with a cryptic TypeError; bools are
    # not counts.
    if isinstance(num_points, bool) or not isinstance(num_points, Integral):
        raise ValueError(
            f"num_points must be an integer of at least 3, got {num_points!r}"
        )
    if num_points < 3:
        raise ValueError("num_points must be at least 3 to form a closed airfoil outline")
    # Non-finite values slip past positivity checks: a NaN/inf chord
    # came back as a zero-volume mesh with inverted bounds, and a
    # NaN/inf span or angle of attack died inside pyvista with a
    # cryptic "matrix must have finite values" error.
    if not math.isfinite(chord) or chord <= 0:
        raise ValueError("chord must be positive and finite")
    if not math.isfinite(span) or span <= 0:
        raise ValueError("span must be positive and finite")
    if not math.isfinite(aoa_deg):
        raise ValueError("aoa_deg must be finite")

    m = int(naca_str[0]) / 100.0
    p = int(naca_str[1]) / 10.0
    t = int(naca_str[2:]) / 100.0

    # A cambered label with position 0 (e.g. "4012") claims camber that is
    # never applied: the `p > 0` branch below is skipped, so it silently
    # builds the same symmetric airfoil as "0012". Reject it like the
    # other degenerate inputs instead.
    if m > 0 and p == 0:
        raise ValueError(
            "NACA camber position must be greater than zero when camber "
            f"is non-zero, got {naca_str!r}"
        )

    # A zero-thickness label (e.g. "0000") builds a zero-volume "mesh":
    # the upper and lower surfaces coincide, so the extrusion has no
    # volume at all. The 2D generator rejects it too — reject it here
    # like the other degenerate inputs instead.
    if t == 0:
        raise ValueError(
            "NACA thickness must be greater than zero, "
            f"got {naca_str!r}"
        )

    beta = np.linspace(0, np.pi, num_points)
    x = 0.5 * (1 - np.cos(beta))  
    
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)

    if p > 0:
        mask1 = x < p
        mask2 = x >= p
        if np.any(mask1):
            yc[mask1] = (m / p**2) * (2 * p * x[mask1] - x[mask1]**2)  # type: ignore
            dyc_dx[mask1] = (2 * m / p**2) * (p - x[mask1])  # type: ignore
        if np.any(mask2):
            yc[mask2] = (m / (1 - p)**2) * ((1 - 2 * p) + 2 * p * x[mask2] - x[mask2]**2)  # type: ignore
            dyc_dx[mask2] = (2 * m / (1 - p)**2) * (p - x[mask2])  # type: ignore

    theta = np.arctan(dyc_dx)

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Combine to form closed loop (trailing edge to leading edge, back to trailing edge)
    x_coords = np.concatenate((xu[::-1], xl[1:]))  # type: ignore
    y_coords = np.concatenate((yu[::-1], yl[1:]))  # type: ignore
    z_coords = np.zeros_like(x_coords)

    # Scale to chord length and center around aerodynamic center (approx 0.25 chord)
    points = np.column_stack((x_coords * chord - 0.25 * chord, y_coords * chord, z_coords))
    
    # Create the 2D polygon surface
    poly = pv.PolyData(points)
    faces = [len(points)] + list(range(len(points)))
    poly.faces = np.array(faces)
    
    # Triangulate to get a filled 2D surface
    surface = poly.delaunay_2d()
    
    # Extrude the surface along Z to create a 3D wing
    mesh = surface.extrude([0, 0, span], capping=True)
    mesh.translate([0, 0, -span / 2.0], inplace=True)
    
    # Rotate by angle of attack
    mesh.rotate_z(-aoa_deg, inplace=True)
    
    return mesh

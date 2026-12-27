import math
from numbers import Integral, Real

import numpy as np


def _validate_shape_and_centre(shape, cx, cy):
    """Return (ny, nx) for a usable grid shape and finite centre.

    A negative shape died inside np.zeros, a float shape with a cryptic
    TypeError, a zero dimension silently returned an empty mask, and a
    NaN/inf centre died converting the bounding box to int (ValueError
    / OverflowError). Reject all of them up front with a clear message.
    A finite centre far off-grid is still allowed: it returns an empty
    mask, as before.
    """
    try:
        ny, nx = shape
    except (TypeError, ValueError):
        raise ValueError(f"shape must be a (ny, nx) pair, got {shape!r}") from None
    if (
        isinstance(ny, bool) or isinstance(nx, bool)
        or not isinstance(ny, Integral) or not isinstance(nx, Integral)
        or ny <= 0 or nx <= 0
    ):
        raise ValueError(
            f"shape dimensions must be positive integers, got {shape!r}"
        )
    for name, value in (("cx", cx), ("cy", cy)):
        if isinstance(value, bool) or not isinstance(value, Real) \
                or not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
    return int(ny), int(nx)


def generate_naca4(shape, cx, cy, chord, naca_string, aoa_deg=0):
    """
    Generates a boolean mask on a 2D grid containing a NACA 4-digit airfoil.
    """
    # A non-positive chord used to slip through to a silently empty mask
    # (chord=0 short-circuits the bounding box; a negative chord inverts
    # it) — the same silent-degenerate pattern generate_naca_airfoil
    # already rejects. Fail loudly instead.
    if not math.isfinite(chord) or chord <= 0:
        raise ValueError(f"chord must be positive and finite, got {chord!r}")
    # A NaN angle of attack used to slip through every comparison and
    # silently return an empty mask; reject it like the other
    # degenerate inputs.
    if not math.isfinite(aoa_deg):
        raise ValueError(f"aoa_deg must be finite, got {aoa_deg!r}")

    ny, nx = _validate_shape_and_centre(shape, cx, cy)
    mask = np.zeros((ny, nx), dtype=bool)

    # Invalid labels return an empty mask (see tests), but a non-string
    # label died in len() and a non-ASCII digit like "²" passes
    # str.isdigit() yet crashes int() below — the same trap the typed
    # input box already guards against. Treat both as invalid labels.
    if (
        not isinstance(naca_string, str)
        or len(naca_string) != 4
        or not (naca_string.isascii() and naca_string.isdigit())
    ):
        return mask
        
    m = int(naca_string[0]) / 100.0
    p = int(naca_string[1]) / 10.0
    t = int(naca_string[2:]) / 100.0

    # A cambered label with position 0 (e.g. "4012") claims camber that is
    # never applied: the `p > 0` branch below is skipped, so it silently
    # renders the same symmetric airfoil as "0012". Reject it like the
    # other degenerate inputs instead.
    if m > 0 and p == 0:
        raise ValueError(
            "NACA camber position must be greater than zero when camber "
            f"is non-zero, got {naca_string!r}"
        )

    # A zero-thickness label (e.g. "0000", "2400") renders as a 1-pixel
    # line or a 2-pixel sliver, not an airfoil — the same degenerate
    # input the input box already rejects and the stepping rules clamp
    # away from. Fail loudly instead.
    if t == 0:
        raise ValueError(
            "NACA thickness must be greater than zero, "
            f"got {naca_string!r}"
        )

    aoa_rad = np.radians(aoa_deg)
    cos_a = np.cos(-aoa_rad)
    sin_a = np.sin(-aoa_rad)
    
    # We will iterate over a generous bounding box to map coords
    R = chord * 1.5
    y_min, y_max = max(0, int(cy - R)), min(ny, int(cy + R))
    x_min, x_max = max(0, int(cx - R)), min(nx, int(cx + R))
    
    if y_max <= y_min or x_max <= x_min:
        return mask
        
    y_idx, x_idx = np.ogrid[y_min:y_max, x_min:x_max]
    
    dx = x_idx - cx
    dy = y_idx - cy
    
    # Inverse rotation to align with standard normalized coordinate space
    x_rot = dx * cos_a - dy * sin_a
    y_rot = dx * sin_a + dy * cos_a
    
    # Shift from center to leading-edge
    x_local = x_rot + chord / 2.0
    y_local = -y_rot # Invert Y for math standard upward positive
    
    x_norm = x_local / chord
    valid_mask = (x_norm >= 0.0) & (x_norm <= 1.0)
    
    # Evaluate thickness and camber only where valid
    x_n_val = x_norm[valid_mask]
    
    yt = 5.0 * t * (0.2969 * np.sqrt(x_n_val) - 0.1260 * x_n_val - 
                    0.3516 * x_n_val**2 + 0.2843 * x_n_val**3 - 0.1015 * x_n_val**4)
                    
    yc = np.zeros_like(x_n_val)
    if p > 0:
        front = x_n_val < p
        back = ~front
        
        yc[front] = (m / p**2) * (2 * p * x_n_val[front] - x_n_val[front]**2)
        yc[back] = (m / (1 - p)**2) * ((1 - 2 * p) + 2 * p * x_n_val[back] - x_n_val[back]**2)
        
    y_upper = (yc + yt) * chord
    y_lower = (yc - yt) * chord
    
    y_loc_val = y_local[valid_mask]
    inside = (y_loc_val <= y_upper) & (y_loc_val >= y_lower)
    
    sub_mask = np.zeros_like(valid_mask, dtype=bool)
    sub_mask[valid_mask] = inside
    
    mask[y_min:y_max, x_min:x_max] = sub_mask
    return mask

def generate_kfm(shape, cx, cy, chord, kfm_type, thickness_pct=0.09, aoa_deg=0):
    """
    Generates a boolean mask for stepped Kline-Fogleman airfoils.
    """
    ny, nx = _validate_shape_and_centre(shape, cx, cy)
    mask = np.zeros((ny, nx), dtype=bool)

    # An unknown type used to fall through every step branch and silently
    # return a flat plate; a zero/negative thickness likewise produced a
    # degenerate sliver or an empty mask. Fail loudly instead.
    if kfm_type not in (1, 2, 3, 4):
        raise ValueError(f"kfm_type must be 1, 2, 3 or 4, got {kfm_type!r}")
    # NaN thickness likewise slipped past the positivity check and
    # silently returned an empty mask.
    if not math.isfinite(thickness_pct) or thickness_pct <= 0:
        raise ValueError(
            f"thickness_pct must be positive and finite, got {thickness_pct!r}"
        )
    if not math.isfinite(chord) or chord <= 0:
        raise ValueError(f"chord must be positive and finite, got {chord!r}")
    if not math.isfinite(aoa_deg):
        raise ValueError(f"aoa_deg must be finite, got {aoa_deg!r}")

    aoa_rad = np.radians(aoa_deg)
    cos_a = np.cos(-aoa_rad)
    sin_a = np.sin(-aoa_rad)
    
    R = chord * 1.5
    y_min, y_max = max(0, int(cy - R)), min(ny, int(cy + R))
    x_min, x_max = max(0, int(cx - R)), min(nx, int(cx + R))
    
    if y_max <= y_min or x_max <= x_min:
        return mask
        
    y_idx, x_idx = np.ogrid[y_min:y_max, x_min:x_max]
    
    dx = x_idx - cx
    dy = y_idx - cy
    
    x_rot = dx * cos_a - dy * sin_a
    y_rot = dx * sin_a + dy * cos_a
    
    x_local = x_rot + chord / 2.0
    y_local = -y_rot
    
    x_norm = x_local / chord
    valid_mask = (x_norm >= 0.0) & (x_norm <= 1.0)
    
    x_n_val = x_norm[valid_mask]
    y_loc_val = y_local[valid_mask] / chord
    
    # Base thin flat surface line
    base_t = thickness_pct * 0.4
    y_upper = np.ones_like(x_n_val) * base_t
    y_lower = np.ones_like(x_n_val) * (-base_t)
    
    # Leading edge simple rounding approximation
    le = np.where(x_n_val < 0.05, np.sqrt(x_n_val / 0.05), 1.0)
    y_upper *= le
    y_lower *= le
    
    thickness = thickness_pct
    
    # Apply steps based on kfm type
    if kfm_type == 1:
        # Bottom step at 40%
        y_lower = np.where(x_n_val < 0.40, -thickness, y_lower)
    elif kfm_type == 2:
        # Top step at 50%
        y_upper = np.where(x_n_val < 0.50, thickness, y_upper)
    elif kfm_type == 3:
        # Two top steps at 50%, 75%: full thickness before 50%,
        # 0.70x thickness between 50% and 75%, thin base after 75%.
        y_upper = np.where(x_n_val < 0.50, thickness, y_upper)
        y_upper = np.where(
            (x_n_val >= 0.50) & (x_n_val < 0.75), thickness * 0.70, y_upper
        )
    elif kfm_type == 4:
        # Sym steps at 50%
        y_upper = np.where(x_n_val < 0.50, thickness, y_upper)
        y_lower = np.where(x_n_val < 0.50, -thickness, y_lower)
        
    inside = (y_loc_val <= y_upper) & (y_loc_val >= y_lower)
    
    sub_mask = np.zeros_like(valid_mask, dtype=bool)
    sub_mask[valid_mask] = inside
    
    mask[y_min:y_max, x_min:x_max] = sub_mask
    return mask

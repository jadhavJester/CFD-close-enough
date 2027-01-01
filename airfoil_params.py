"""Helpers for NACA 4-digit airfoil labels used by the interactive wind tunnel.

These pure functions were extracted from the pygame event loop in ``main.py``
so the camber/position/thickness stepping logic is unit-testable. A label has
the form ``"NACA{m}{p}{t:02d}"`` where ``m`` is the camber digit (0-9),
``p`` is the camber-position digit (0-9) and ``t`` is the thickness digits
(01-40).
"""


def parse_naca(airfoil_str):
    """Parse a ``"NACA...."`` label into (camber, position, thickness) ints.

    Returns ``None`` when the label is not a valid 4-digit NACA string
    (e.g. a KFM preset), so callers can leave other labels untouched.
    """
    # Only ASCII digits count: int() also accepts signs, spaces and
    # non-ASCII decimal digits, so "NACA24-1" parsed as thickness -1
    # (stepping it rebuilt the degenerate "NACA2400") and "NACA24 2"
    # as thickness 2. A non-string label died in startswith instead of
    # returning None like other non-NACA labels.
    if (
        isinstance(airfoil_str, str)
        and airfoil_str.startswith("NACA")
        and len(airfoil_str) == 8
        and airfoil_str[4:].isascii()
        and airfoil_str[4:].isdigit()
    ):
        return int(airfoil_str[4]), int(airfoil_str[5]), int(airfoil_str[6:8])
    return None


def build_naca(m, p, t):
    """Rebuild a NACA label from its camber, position and thickness digits."""
    return f"NACA{m}{p}{t:02d}"


def is_valid_typed_naca(user_text):
    """Whether a string typed in the NACA input box is a usable airfoil.

    The box accepts any 4 digits, but thickness 00 is degenerate:
    ``generate_naca4`` renders it as a 1-pixel line, not an airfoil, and
    the Q/A/W/S/E/D stepping rules already clamp thickness to 1-40. The
    input box rejects it like any other unusable label, and likewise
    rejects thickness above the supported 40 (e.g. "2499" rendered a
    near-circular blob, then one E step clamped it straight to 40).
    A cambered label with position 0 (e.g. "4012") is likewise
    unusable: the camber line is never applied, so it would render as
    the symmetric airfoil — and ``generate_naca4`` now rejects it, so
    accepting it here would crash the app from the event loop.
    Only ASCII digits count: ``str.isdigit`` also accepts characters
    like "²" that ``int()`` then rejects, which crashed this check.
    """
    if not isinstance(user_text, str):
        return False
    if len(user_text) != 4 or not (user_text.isascii() and user_text.isdigit()):
        return False
    if not 1 <= int(user_text[2:]) <= 40:
        return False
    return not (int(user_text[0]) > 0 and user_text[1] == "0")


def step_naca_param(airfoil_str, key):
    """Apply one Q/A/W/S/E/D keyboard step to a NACA label.

    Returns the updated label, or the input unchanged when it is not a
    NACA label. Digit ranges are clamped to the values ``main.py`` supports:
    camber 0-9, position 0-9, thickness 1-40. A cambered label always keeps
    a position of 1-9: stepping the position down stops at 1 while camber
    is non-zero (position 0 would drop the camber line entirely), and
    introducing camber to a symmetric label defaults the position to 4,
    the standard mid-chord position of the app's default NACA2412.
    """
    params = parse_naca(airfoil_str)
    if params is None or not isinstance(key, str):
        return airfoil_str
    m, p, t = params
    key = key.lower()
    if key == "q":      # increase camber
        m = min(m + 1, 9)
        if m > 0 and p == 0:
            p = 4
    elif key == "a":    # decrease camber
        m = max(m - 1, 0)
    elif key == "w":    # move camber position forward
        p = min(p + 1, 9)
    elif key == "s":    # move camber position backward
        p = max(p - 1, 1 if m > 0 else 0)
    elif key == "e":    # increase thickness
        t = min(t + 1, 40)
    elif key == "d":    # decrease thickness
        t = max(t - 1, 1)
    if key in ("q", "a", "w", "s", "e", "d"):
        # An already out-of-range thickness repairs into the supported
        # 1-40 instead of staying invalid: stepping down from "2499"
        # used to land on 98, and stepping camber on "2400" kept the
        # degenerate zero thickness generate_naca4 rejects.
        t = min(max(t, 1), 40)
    return build_naca(m, p, t)

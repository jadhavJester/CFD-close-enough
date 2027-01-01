"""Tests for airfoil_params.py — the NACA 4-digit label stepping helpers."""

from airfoil_params import build_naca, is_valid_typed_naca, parse_naca, step_naca_param


def test_parse_naca_valid_label():
    assert parse_naca("NACA2412") == (2, 4, 12)
    assert parse_naca("NACA0012") == (0, 0, 12)


def test_parse_naca_rejects_non_naca_labels():
    assert parse_naca("KFM2") is None
    assert parse_naca("NACA012") is None       # not 4 digits
    assert parse_naca("NACA00122") is None
    assert parse_naca("NACA00a2") is None      # non-digit digits
    # int() accepts signs, spaces and non-ASCII decimal digits, so these
    # used to parse ("NACA24-1" as thickness -1, which stepping rebuilt
    # as the degenerate "NACA2400") instead of being rejected.
    assert parse_naca("NACA24-1") is None
    assert parse_naca("NACA24 2") is None
    assert parse_naca("NACA٢٤١٢") is None
    # A non-string label returns None like other non-NACA labels instead
    # of dying in startswith.
    assert parse_naca(None) is None
    assert parse_naca(2412) is None


def test_build_naca_roundtrip():
    label = "NACA2412"
    m, p, t = parse_naca(label)
    assert build_naca(m, p, t) == label


def test_step_naca_param_camber_keys():
    assert step_naca_param("NACA2412", "q") == "NACA3412"
    assert step_naca_param("NACA2412", "a") == "NACA1412"
    # clamps at the digit bounds
    assert step_naca_param("NACA9412", "q") == "NACA9412"
    assert step_naca_param("NACA0412", "a") == "NACA0412"


def test_step_naca_param_position_keys():
    assert step_naca_param("NACA2412", "w") == "NACA2512"
    # Regression: the S key used to be a no-op (params[1] - 0) and never
    # decreased the camber position.
    assert step_naca_param("NACA2412", "s") == "NACA2312"
    assert step_naca_param("NACA2912", "w") == "NACA2912"
    # A cambered label never steps to position 0: that would drop the
    # camber line entirely (generate_naca4 rejects such labels).
    assert step_naca_param("NACA2112", "s") == "NACA2112"
    # An already-invalid label repairs itself instead of staying invalid.
    assert step_naca_param("NACA2012", "s") == "NACA2112"
    # Symmetric labels can still step down to position 0 (it is inert).
    assert step_naca_param("NACA0112", "s") == "NACA0012"


def test_step_naca_param_introducing_camber_defaults_position():
    # Adding camber to a symmetric label defaults the position to 4, the
    # standard mid-chord position — position 0 would drop the camber line.
    assert step_naca_param("NACA0012", "q") == "NACA1412"
    # A non-zero position is kept as-is.
    assert step_naca_param("NACA0912", "q") == "NACA1912"


def test_step_naca_param_thickness_keys():
    assert step_naca_param("NACA2412", "e") == "NACA2413"
    assert step_naca_param("NACA2412", "d") == "NACA2411"
    assert step_naca_param("NACA2440", "e") == "NACA2440"
    assert step_naca_param("NACA2401", "d") == "NACA2401"
    # An already out-of-range thickness repairs into 1-40 on any step:
    # stepping down from 99 used to land on 98, still above the clamp,
    # and stepping camber on a zero-thickness label kept the degenerate
    # thickness generate_naca4 rejects.
    assert step_naca_param("NACA2499", "d") == "NACA2440"
    assert step_naca_param("NACA2499", "q") == "NACA3440"
    assert step_naca_param("NACA2400", "q") == "NACA3401"
    # An unrecognised key is not a step and leaves the label as-is.
    assert step_naca_param("NACA2499", "x") == "NACA2499"


def test_step_naca_param_leaves_non_naca_labels_untouched():
    for key in ("q", "a", "w", "s", "e", "d"):
        assert step_naca_param("KFM2", key) == "KFM2"


def test_step_naca_param_non_string_key_leaves_label_untouched():
    # A non-string key used to die in key.lower().
    assert step_naca_param("NACA2412", None) == "NACA2412"
    assert step_naca_param("NACA2412", 1) == "NACA2412"


def test_step_naca_param_keys_are_case_insensitive():
    assert step_naca_param("NACA2412", "S") == "NACA2312"
    assert step_naca_param("NACA2412", "Q") == "NACA3412"


def test_is_valid_typed_naca():
    assert is_valid_typed_naca("2412")
    assert is_valid_typed_naca("0012")  # symmetric, zero camber is fine
    # Thickness 00 renders as a 1-pixel line, not an airfoil.
    assert not is_valid_typed_naca("0000")
    assert not is_valid_typed_naca("2400")
    # A cambered label with position 0 claims camber that is never
    # applied (it renders as the symmetric airfoil), and generate_naca4
    # now rejects it — so the input box must too, or the app would crash
    # from the event loop.
    assert not is_valid_typed_naca("4012")
    assert not is_valid_typed_naca("9012")
    # Thickness above the supported 40 (the stepping clamp) is rejected
    # too: "2499" rendered a near-circular blob instead of an airfoil.
    assert is_valid_typed_naca("2440")
    assert not is_valid_typed_naca("2441")
    assert not is_valid_typed_naca("2499")
    # Non-ASCII "digits" pass str.isdigit() but crash int(); the check
    # must reject them instead of raising from the event loop.
    assert not is_valid_typed_naca("24²2")
    # Wrong length / non-digits are rejected like before.
    assert not is_valid_typed_naca("012")
    assert not is_valid_typed_naca("24122")
    assert not is_valid_typed_naca("00a2")
    # Non-string input is rejected, not a TypeError from len().
    assert not is_valid_typed_naca(None)
    assert not is_valid_typed_naca(2412)

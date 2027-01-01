"""Tests for lbm_solver.py — D2Q9 Lattice Boltzmann solver."""

import numpy as np
import pytest

from lbm_solver import LBMSolver


def make_solver():
    return LBMSolver(nx=40, ny=20, tau=0.55)


def test_invalid_grid_size_raises():
    # A zero-width grid used to die later with a cryptic IndexError inside
    # step(); a negative size with numpy's "negative dimensions" error.
    # nx=1 is positive yet still degenerate: step()'s outlet condition
    # copies column -2, so it used to crash there with an IndexError.
    for nx, ny in ((0, 20), (40, 0), (-5, 20), (1, 20)):
        with pytest.raises(ValueError, match="grid size must be at least 2 columns"):
            LBMSolver(nx=nx, ny=ny)
    # Non-integer dimensions slipped past the comparisons and died
    # inside np.ones with a cryptic TypeError instead.
    for nx, ny in ((40.5, 20), (40.0, 20), (40, 20.5), (True, 20), (40, "20")):
        with pytest.raises(ValueError, match="grid size must be at least 2 columns"):
            LBMSolver(nx=nx, ny=ny)
    # NumPy integers are still accepted as sizes.
    assert LBMSolver(nx=np.int64(40), ny=np.int64(20)).nx == 40


def test_tau_must_exceed_half():
    # tau <= 0.5 means zero/negative kinematic viscosity: tau=0.4 blows
    # the density field up to ~1e93 within a few hundred steps, and
    # tau=0 divides by zero in the collision step.
    # NaN slips past a plain `tau <= 0.5` comparison and poisons every
    # field on the first step; inf makes 1/tau == 0, disabling collision.
    for tau in (0.5, 0.4, 0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tau must be finite and greater than 0.5"):
            LBMSolver(nx=40, ny=20, tau=tau)
    # The default stays valid.
    assert LBMSolver(nx=40, ny=20).tau == 0.55


def test_weights_sum_to_one_and_opposites_pair():
    s = make_solver()
    assert np.isclose(s.weights.sum(), 1.0)
    for i in range(s.NL):
        opp = s.opposite[i]
        assert s.opposite[opp] == i
        assert s.cxs[opp] == -s.cxs[i]
        assert s.cys[opp] == -s.cys[i]


def test_equilibrium_sums_to_rho():
    s = make_solver()
    rho = np.ones((s.ny, s.nx))
    ux = np.full((s.ny, s.nx), 0.1)
    uy = np.zeros((s.ny, s.nx))
    feq = s.equilibrium(rho, ux, uy)
    assert feq.shape == (s.ny, s.nx, s.NL)
    assert np.allclose(feq.sum(axis=2), rho, atol=1e-10)


def test_equilibrium_rejects_mismatched_shapes():
    # A (1, nx) row used to broadcast silently into a full-grid
    # equilibrium; scalars/lists/mismatched fields died with cryptic
    # IndexError/AttributeError/broadcast errors.
    s = make_solver()
    row = np.ones((1, s.nx))
    with pytest.raises(ValueError, match="must match the solver grid"):
        s.equilibrium(row, np.zeros_like(row), np.zeros_like(row))
    with pytest.raises(ValueError, match="same shape"):
        s.equilibrium(
            np.ones((s.ny, s.nx)), np.zeros((s.ny, s.nx - 1)),
            np.zeros((s.ny, s.nx)),
        )
    with pytest.raises(ValueError, match="1D .* or 2D"):
        s.equilibrium(1.0, 0.1, 0.0)
    # 1D masked/inlet fields of any length still work, lists included.
    feq = s.equilibrium([1.0, 1.0], [0.1, 0.1], [0.0, 0.0])
    assert feq.shape == (2, s.NL)
    assert np.allclose(feq.sum(axis=1), 1.0, atol=1e-10)


def test_equilibrium_rejects_non_finite_and_complex_fields():
    # A NaN/inf cell used to propagate into every population, poisoning
    # the whole field; complex values cast to float with only a
    # ComplexWarning, silently discarding the imaginary part.
    s = make_solver()
    rho = np.ones((s.ny, s.nx))
    ux = np.full((s.ny, s.nx), 0.1)
    uy = np.zeros((s.ny, s.nx))
    for bad in (float("nan"), float("inf"), float("-inf")):
        poisoned = rho.copy()
        poisoned[0, 0] = bad
        with pytest.raises(ValueError, match="rho must contain only finite"):
            s.equilibrium(poisoned, ux, uy)
        poisoned = ux.copy()
        poisoned[0, 0] = bad
        with pytest.raises(ValueError, match="ux must contain only finite"):
            s.equilibrium(rho, poisoned, uy)
    with pytest.raises(ValueError, match="rho must be real"):
        s.equilibrium(rho.astype(complex), ux, uy)
    with pytest.raises(ValueError, match="uy must be real"):
        s.equilibrium(rho, ux, uy.astype(complex))


def test_reset_state():
    s = make_solver()
    assert s.rho.shape == (s.ny, s.nx)
    assert np.allclose(s.rho, 1.0)
    assert not s.obstacle.any()
    speed = s.get_velocity_field()
    assert speed.shape == (s.ny, s.nx)
    assert np.allclose(speed, s.v_in)


def test_steps_stay_finite_and_positive():
    s = make_solver()
    for _ in range(10):
        s.step()
    assert np.isfinite(s.rho).all()
    assert (s.rho > 0).all()
    assert np.isfinite(s.get_velocity_field()).all()


def test_obstacle_velocity_stays_zero():
    s = make_solver()
    mask = np.zeros((s.ny, s.nx), dtype=bool)
    mask[8:12, 15:20] = True
    s.set_obstacle(mask)
    for _ in range(5):
        s.step()
    assert (s.ux[mask] == 0).all()
    assert (s.uy[mask] == 0).all()


def test_block_obstacle_has_positive_drag_and_no_lift():
    # Regression: calculate_forces used to return the force on the FLUID,
    # so drag came out negative and the HUD showed e.g. "Drag Force: -X N".
    # Drag on the obstacle must point downstream (+x); a symmetric block
    # in the middle of the flow has no lift by symmetry.
    s = make_solver()
    mask = np.zeros((s.ny, s.nx), dtype=bool)
    mask[8:12, 15:20] = True
    s.set_obstacle(mask)
    for _ in range(100):
        s.step()
    assert np.isfinite([s.lift, s.drag]).all()
    assert s.drag > 0
    assert s.lift == pytest.approx(0.0, abs=1e-9)


def test_lift_sign_follows_angle_of_attack():
    # NACA 2412 is cambered, so it lifts a little even at 0 degrees, and
    # lift grows with angle of attack (nose-up on screen = positive).
    from airfoils import generate_naca4

    def lift_at(aoa):
        s = LBMSolver(nx=150, ny=60, tau=0.55)
        mask = generate_naca4((60, 150), 150 // 4, 60 // 2, 40, "2412", aoa)
        s.set_obstacle(mask)
        for _ in range(300):
            s.step()
        return s.lift, s.drag

    lift_neg, drag_neg = lift_at(-10)
    lift_pos, drag_pos = lift_at(10)
    assert lift_pos > 0 > lift_neg
    # Drag stays positive (downstream) at either angle of attack.
    assert drag_pos > 0 and drag_neg > 0


def test_get_pressure_field_tracks_density():
    # Pressure is proportional to density in LBM (P = rho * cs^2), so
    # the field is the density field itself, at reset and after stepping.
    s = make_solver()
    assert s.get_pressure_field().shape == (s.ny, s.nx)
    assert np.array_equal(s.get_pressure_field(), s.rho)
    for _ in range(10):
        s.step()
    assert np.array_equal(s.get_pressure_field(), s.rho)


def test_no_obstacle_means_no_forces():
    s = make_solver()
    for _ in range(50):
        s.step()
    assert s.lift == 0.0
    assert s.drag == 0.0


def test_set_obstacle_rejects_wrong_shape():
    # A wrong-shaped mask used to fail later with a cryptic boolean-index
    # error from inside step(); reject it at the call site instead.
    s = make_solver()
    with pytest.raises(ValueError, match="does not match solver grid"):
        s.set_obstacle(np.zeros((5, 5), dtype=bool))
    # The solver is still usable after the rejected call.
    s.set_obstacle(np.zeros((s.ny, s.nx), dtype=bool))
    s.step()
    assert np.isfinite(s.rho).all()


def test_solver_state_does_not_alias_caller_arrays():
    # set_obstacle used np.asarray, which returns a bool array unchanged:
    # mutating the caller's mask afterwards changed the solver's obstacle
    # without zeroing the new cells' velocity. Likewise
    # get_pressure_field handed out self.rho itself.
    s = make_solver()
    mask = np.zeros((s.ny, s.nx), dtype=bool)
    s.set_obstacle(mask)
    mask[5, 5] = True
    assert not s.obstacle[5, 5]

    pressure = s.get_pressure_field()
    pressure[0, 0] = 999.0
    assert s.rho[0, 0] != 999.0

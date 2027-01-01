import math
from numbers import Integral

import numpy as np

class LBMSolver:
    def __init__(self, nx=400, ny=150, tau=0.55):
        # Reject degenerate setups up front: a zero-width grid used to
        # die later with a cryptic IndexError inside step(), and tau <= 0.5
        # means zero or negative kinematic viscosity ((tau - 0.5) / 3),
        # which blows the density field up within a few hundred steps
        # (tau=0 even divides by zero in the collision step). nx=1 slips
        # past the positivity check but step()'s outlet condition copies
        # column -2, which does not exist on a one-column grid; a NaN tau
        # slips past the comparison (NaN comparisons are False) and
        # poisons every field on the first step, and tau=inf disables
        # collision entirely (1/tau == 0). Non-integer dimensions
        # (nx=40.5, even nx=40.0) slipped past the comparisons and died
        # inside np.ones with a cryptic TypeError; bools are not sizes.
        if (
            isinstance(nx, bool) or isinstance(ny, bool)
            or not isinstance(nx, Integral) or not isinstance(ny, Integral)
            or nx < 2 or ny <= 0
        ):
            raise ValueError(
                f"grid size must be at least 2 columns by 1 row, got nx={nx}, ny={ny}"
            )
        nx, ny = int(nx), int(ny)
        if not math.isfinite(tau) or tau <= 0.5:
            raise ValueError(
                f"tau must be finite and greater than 0.5 for a stable "
                f"LBM viscosity, got {tau}"
            )
        self.nx = nx
        self.ny = ny
        self.tau = tau
        
        # D2Q9 lattice parameters
        self.NL = 9
        self.cxs = np.array([0, 1, 0, -1,  0, 1, -1, -1,  1])
        self.cys = np.array([0, 0, 1,  0, -1, 1,  1, -1, -1])
        self.weights = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
        self.opposite = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
        
        # Macroscopic inlet velocity
        self.v_in = 0.1
        
        self.reset()
        
    def reset(self):
        # Initialize fields
        self.rho = np.ones((self.ny, self.nx))
        self.ux = np.ones((self.ny, self.nx)) * self.v_in
        self.uy = np.zeros((self.ny, self.nx))
        
        self.F = self.equilibrium(self.rho, self.ux, self.uy)
        self.obstacle = np.zeros((self.ny, self.nx), dtype=bool)
        
        self.lift = 0.0
        self.drag = 0.0

    def set_obstacle(self, obstacle_mask):
        """Update the boolean mask of solid boundaries"""
        # Copy, don't alias: main.py passes its own obstacle array and
        # mutates it while drawing, and np.asarray on a bool array
        # returns the same object — the solver's mask would change
        # behind its back, with the new cells' velocity never zeroed.
        obstacle_mask = np.array(obstacle_mask, dtype=bool, copy=True)
        if obstacle_mask.shape != (self.ny, self.nx):
            raise ValueError(
                f"obstacle mask shape {obstacle_mask.shape} does not match "
                f"solver grid {(self.ny, self.nx)}"
            )
        self.obstacle = obstacle_mask
        self.ux[self.obstacle] = 0
        self.uy[self.obstacle] = 0
        # Re-calc equilibrium on boundaries to prevent instablities
        self.F[self.obstacle, :] = self.equilibrium(self.rho[self.obstacle], 
                                                    self.ux[self.obstacle], 
                                                    self.uy[self.obstacle])

    def equilibrium(self, rho, ux, uy):
        """Calculate the equilibrium distribution function"""
        # Validate shapes up front: a scalar died with a cryptic
        # IndexError, a list with AttributeError, mismatched fields
        # with a broadcast error — and worst, a (1, nx) row silently
        # broadcast into a full (ny, nx, NL) equilibrium, filling
        # every row with the same density. Full fields must match the
        # grid exactly; masked/inlet fields are 1D of any length.
        # Complex fields cast to float with only a ComplexWarning,
        # silently discarding the imaginary part; reject them before
        # the cast. Non-finite values are checked after it below.
        for name, field in (("rho", rho), ("ux", ux), ("uy", uy)):
            if np.iscomplexobj(field):
                raise ValueError(f"{name} must be real, got complex values")
        rho = np.asarray(rho, dtype=float)
        ux = np.asarray(ux, dtype=float)
        uy = np.asarray(uy, dtype=float)
        # A NaN/inf density or velocity used to propagate silently into
        # every population, poisoning the whole field from one cell.
        for name, field in (("rho", rho), ("ux", ux), ("uy", uy)):
            if not np.isfinite(field).all():
                raise ValueError(f"{name} must contain only finite values")
        if rho.shape != ux.shape or rho.shape != uy.shape:
            raise ValueError(
                f"rho, ux and uy must have the same shape, got "
                f"{rho.shape}, {ux.shape} and {uy.shape}"
            )
        if rho.ndim == 2 and rho.shape != (self.ny, self.nx):
            raise ValueError(
                f"2D fields must match the solver grid {(self.ny, self.nx)}, "
                f"got {rho.shape}"
            )
        if rho.ndim not in (1, 2):
            raise ValueError(
                f"fields must be 1D (masked/inlet) or 2D (full grid), "
                f"got shape {rho.shape}"
            )
        # Support both full fields and masked 1D fields
        if rho.ndim == 2:
            Feq = np.zeros((self.ny, self.nx, self.NL))
            usqr = 1.5 * (ux**2 + uy**2)
            for i in range(self.NL):
                cu = 3 * (self.cxs[i]*ux + self.cys[i]*uy)
                Feq[:, :, i] = rho * self.weights[i] * (1 + cu + 0.5*cu**2 - usqr)
        else:
            Feq = np.zeros((rho.shape[0], self.NL))
            usqr = 1.5 * (ux**2 + uy**2)
            for i in range(self.NL):
                cu = 3 * (self.cxs[i]*ux + self.cys[i]*uy)
                Feq[:, i] = rho * self.weights[i] * (1 + cu + 0.5*cu**2 - usqr)
        return Feq
        
    def step(self):
        """Perform one LBM time step"""
        # 1. Collision step
        Feq = self.equilibrium(self.rho, self.ux, self.uy)
        F_post = self.F - (1.0 / self.tau) * (self.F - Feq)
        
        # 2. Obstacle Bounce-Back (No-slip boundary)
        # Particles hitting the obstacle bounce back in the opposite direction
        F_bnd = np.zeros_like(self.F)
        for i in range(self.NL):
             F_bnd[self.obstacle, i] = self.F[self.obstacle, self.opposite[i]]
             
        F_post[self.obstacle, :] = F_bnd[self.obstacle, :]
        
        # 3. Streaming step
        for i in range(self.NL):
            self.F[:, :, i] = np.roll(np.roll(F_post[:, :, i], self.cxs[i], axis=1), self.cys[i], axis=0)
            
        # 4. Boundary Conditions
        # Inlet (Left edge)
        self.ux[:, 0] = self.v_in
        self.uy[:, 0] = 0
        self.rho[:, 0] = 1.0
        F_inlet = self.equilibrium(self.rho[:, 0], self.ux[:, 0], self.uy[:, 0])
        for i in range(self.NL):
            self.F[:, 0, i] = F_inlet[:, i]
            
        # Outlet (Right edge) - Zero gradient
        for i in range(self.NL):
            self.F[:, -1, i] = self.F[:, -2, i]
            
        # Top and Bottom boundaries are currently periodic via np.roll
            
        # 5. Macroscopic variables update
        self.rho = np.sum(self.F, axis=2)
        
        # Prevent division by zero
        rho_safe = np.where(self.rho > 0.1, self.rho, 1.0)
        
        ux_new = sum(self.F[:,:,i] * self.cxs[i] for i in range(self.NL)) / rho_safe
        uy_new = sum(self.F[:,:,i] * self.cys[i] for i in range(self.NL)) / rho_safe
        
        self.ux = np.clip(ux_new, -0.5, 0.5) # Stability enforcing
        self.uy = np.clip(uy_new, -0.5, 0.5)
        
        self.ux[self.obstacle] = 0
        self.uy[self.obstacle] = 0
        
        # Calculate forces
        self.calculate_forces()

    def calculate_forces(self):
        """Calculate lift and drag via momentum exchange"""
        drag = 0.0
        lift = 0.0
        
        for i in range(1, self.NL):
             momentum_x = self.cxs[i]
             momentum_y = self.cys[i]
             # Momentum exchanged at the obstacle when populations bounce back.
             # This sum is the force on the FLUID: the flow loses +x momentum
             # to the obstacle, so it comes out negative. Drag on the obstacle
             # is the reaction to that, hence the minus sign.
             bounce_amount = self.F[self.obstacle, self.opposite[i]]
             drag -= np.sum(2 * bounce_amount * momentum_x)
             # Lift needs no sign flip: grid +y points down on screen, so
             # the y-sum already reads as physical lift (up positive).
             lift += np.sum(2 * bounce_amount * momentum_y)
             
        # Smooth forces for readable output
        smooth_factor = 0.05
        self.drag = self.drag * (1 - smooth_factor) + drag * smooth_factor
        self.lift = self.lift * (1 - smooth_factor) + lift * smooth_factor

    def get_velocity_field(self):
        return np.sqrt(self.ux**2 + self.uy**2)
        
    def get_pressure_field(self):
        # Pressure is proportional to density in LBM: P = rho * (cs^2).
        # Return a copy like get_velocity_field does: handing out
        # self.rho itself lets a caller corrupt the solver's density
        # by writing into the returned array.
        return self.rho.copy()

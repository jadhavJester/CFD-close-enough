import math
import sys
from numbers import Integral, Real

import numpy as np
try:
    import pygame
except ImportError:
    print("Please install pygame via 'pip install pygame'")
    sys.exit(1)

from lbm_solver import LBMSolver
from visualizations import field_to_surface, add_obstacle_to_surface
from airfoils import generate_naca4, generate_kfm
from airfoil_params import is_valid_typed_naca, step_naca_param

# Number-key airfoil presets. Keys 1-3 are the NACA presets; 4-7 select the
# KFM stepped airfoils, which previously had no key at all even though
# apply_airfoil() and the README already supported them.
PRESET_AIRFOILS = {
    '1': 'NACA0012',
    '2': 'NACA2412',
    '3': 'NACA4415',
    '4': 'KFM1',
    '5': 'KFM2',
    '6': 'KFM3',
    '7': 'KFM4',
}


def preset_airfoil_for_key(key):
    """Airfoil label for a number-key preset, or None for other keys."""
    return PRESET_AIRFOILS.get(key)


def inlet_velocity(total_speed):
    """Dimensionless LBM inlet velocity for a wind+aircraft speed (m/s).

    Scaled so 150 m/s maps to 0.15 lattice units, floored/capped to
    keep the solver stable.
    """
    # A NaN speed slipped through min/max (NaN comparisons are False)
    # and silently came out as the 0.01 floor; an infinite speed
    # silently hit the cap. Both mask a broken caller — fail loudly,
    # like the solver's own input validation. A negative speed is the
    # same kind of broken caller (wind + aircraft speed is a magnitude)
    # and likewise silently floored; a bool or string died in
    # math.isfinite with a cryptic TypeError or read as 1 m/s.
    if isinstance(total_speed, bool) or not isinstance(total_speed, Real):
        raise ValueError(
            f"total_speed must be a real number, got {total_speed!r}"
        )
    if not math.isfinite(total_speed):
        raise ValueError(f"total_speed must be finite, got {total_speed!r}")
    if total_speed < 0:
        raise ValueError(
            f"total_speed must not be negative, got {total_speed!r}"
        )
    return max(0.01, min(0.15 * (total_speed / 150.0), 0.25))


def brush_cells(gy, gx, ny, nx, brush_size=3):
    """Grid cells covered by the circular draw/erase brush at (gy, gx).

    The brush range used to stop at gy + brush_size / gx + brush_size
    (exclusive), so the bottom row and right column of the disc were
    never painted and the brush was lopsided. The full disc, clipped
    to the grid, is returned here.
    """
    # A negative brush size silently painted nothing at all, and a
    # float size died inside range() with a cryptic TypeError. A size
    # of 0 is a valid single-cell brush; bools are not sizes.
    if (
        isinstance(brush_size, bool)
        or not isinstance(brush_size, Integral)
        or brush_size < 0
    ):
        raise ValueError(
            f"brush_size must be a non-negative integer, got {brush_size!r}"
        )
    # The centre and grid size had no such guard: a float centre died
    # inside range() with a cryptic TypeError, a bool centre silently
    # painted around row/column 1, and a non-positive grid size
    # silently painted nothing. An off-grid centre is still allowed —
    # the disc is clipped to the grid.
    for name, value in (("gy", gy), ("gx", gx), ("ny", ny), ("nx", nx)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer, got {value!r}")
    if ny <= 0 or nx <= 0:
        raise ValueError(
            f"grid size must be positive, got ny={ny}, nx={nx}"
        )
    return [
        (i, j)
        for i in range(max(0, gy - brush_size), min(ny, gy + brush_size + 1))
        for j in range(max(0, gx - brush_size), min(nx, gx + brush_size + 1))
        if (i - gy) ** 2 + (j - gx) ** 2 <= brush_size ** 2
    ]


def run():
    pygame.init()
    
    nx, ny = 300, 120
    scale = 4
    
    width, height = nx * scale, ny * scale
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Virtual Wind Tunnel - Aircraft Efficiency Simulation")
    
    font = pygame.font.SysFont(None, 24)
    big_font = pygame.font.SysFont(None, 34)
    
    print("Initializing Simulation Engine...")
    solver = LBMSolver(nx=nx, ny=ny, tau=0.55)
    
    obstacle = np.zeros((ny, nx), dtype=bool)
    
    # State variables
    current_airfoil = 'NACA2412'
    aoa = 5.0
    wind_speed = 20.0
    aircraft_speed = 100.0
    
    input_rect = pygame.Rect(width - 160, 10, 140, 32)
    input_active = False
    user_text = ''
    
    def apply_airfoil():
        if current_airfoil.startswith('NACA'):
            naca_str = current_airfoil[4:]
            mask = generate_naca4((ny, nx), nx//4, ny//2, 80, naca_str, aoa)
        else:
            try:
                kfm_type = int(current_airfoil.replace('KFM', ''))
            except ValueError:
                kfm_type = 2
            mask = generate_kfm((ny, nx), nx//4, ny//2, 80, kfm_type, 0.09, aoa)

        obstacle[:] = mask
        # Set the inlet speed BEFORE reset(): reset() initialises the
        # whole velocity field from solver.v_in, so assigning it after
        # (as before) left the field at the old speed with only the
        # inlet column at the new one — e.g. the app started with a
        # 0.10 field feeding a 0.12 inlet.
        solver.v_in = inlet_velocity(wind_speed + aircraft_speed)
        solver.reset()
        solver.set_obstacle(obstacle)

    apply_airfoil()
    
    clock = pygame.time.Clock()
    running = True
    
    sim_steps_per_frame = 10
    drawing = False
    erasing = False
    brush_size = 3

    def paint_at(pos, value):
        gx = int(pos[0] / scale)
        gy = int(pos[1] / scale)
        if 0 <= gx < nx and 0 <= gy < ny:
            for i, j in brush_cells(gy, gx, ny, nx, brush_size):
                obstacle[i, j] = value
            solver.set_obstacle(obstacle)
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if input_rect.collidepoint(event.pos):
                        input_active = True
                    else:
                        input_active = False
                        drawing = True
                        # Paint on the click itself: previously only
                        # mouse motion painted, so a plain click (no
                        # drag) drew nothing at all.
                        paint_at(event.pos, True)
                elif event.button == 3:
                    erasing = True
                    paint_at(event.pos, False)
                    
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1:
                    drawing = False
                elif event.button == 3:
                    erasing = False
                    
            elif event.type == pygame.MOUSEMOTION:
                if drawing or erasing:
                    paint_at(pygame.mouse.get_pos(), drawing)
                        
            elif event.type == pygame.KEYDOWN:
                if input_active:
                    if event.key == pygame.K_RETURN:
                        if is_valid_typed_naca(user_text):
                            current_airfoil = f'NACA{user_text}'
                            apply_airfoil()
                        input_active = False
                        user_text = ''
                    elif event.key == pygame.K_ESCAPE:
                        input_active = False
                        user_text = ''
                    elif event.key == pygame.K_BACKSPACE:
                        user_text = user_text[:-1]
                    elif event.unicode.isascii() and event.unicode.isdigit() and len(user_text) < 4:
                        user_text += event.unicode
                else:
                    if event.key == pygame.K_r:
                        solver.reset()
                        solver.set_obstacle(obstacle)
                    elif event.key == pygame.K_c:
                        obstacle.fill(False)
                        solver.set_obstacle(obstacle)
                    elif (preset := preset_airfoil_for_key(event.unicode)) is not None:
                        current_airfoil = preset
                        apply_airfoil()
                    elif event.key == pygame.K_UP: # AOA increment
                        aoa += 1.0
                        apply_airfoil()
                    elif event.key == pygame.K_DOWN:
                        aoa -= 1.0
                        apply_airfoil()
                    elif event.key == pygame.K_RIGHT: # Speed increment
                        aircraft_speed += 10.0
                        apply_airfoil()
                    elif event.key == pygame.K_LEFT:
                        aircraft_speed = max(0.0, aircraft_speed - 10.0)
                        apply_airfoil()
                    elif event.key == pygame.K_q: # Increase camber
                        current_airfoil = step_naca_param(current_airfoil, 'q')
                        apply_airfoil()
                    elif event.key == pygame.K_a: # Decrease camber
                        current_airfoil = step_naca_param(current_airfoil, 'a')
                        apply_airfoil()
                    elif event.key == pygame.K_w: # Increase camber pos
                        current_airfoil = step_naca_param(current_airfoil, 'w')
                        apply_airfoil()
                    elif event.key == pygame.K_s: # Decrease camber pos
                        current_airfoil = step_naca_param(current_airfoil, 's')
                        apply_airfoil()
                    elif event.key == pygame.K_e: # Increase thickness
                        current_airfoil = step_naca_param(current_airfoil, 'e')
                        apply_airfoil()
                    elif event.key == pygame.K_d: # Decrease thickness
                        current_airfoil = step_naca_param(current_airfoil, 'd')
                        apply_airfoil()

        # Physics computations
        for _ in range(sim_steps_per_frame):
            solver.step()

        # Rendering
        vel_field = solver.get_velocity_field()
        
        surf = field_to_surface(vel_field, vmin=0.0, vmax=solver.v_in * 2.0, cmap='jet')
        add_obstacle_to_surface(surf, solver.obstacle, color=(20, 20, 20))
        
        if surf is not None:
            scaled_surf = pygame.transform.scale(surf, (width, height))
            screen.blit(scaled_surf, (0, 0))
            
        # Draw HUD Metrics
        # Map LBM to physical parameters inspired by virtual-wind-tunnel
        total_speed = wind_speed + aircraft_speed
        velocity_scale = total_speed / solver.v_in if solver.v_in > 0 else 1.0
        
        max_vel = np.max(vel_field) * velocity_scale
        rho = 1.225
        p_dyn = 0.5 * rho * abs((max_vel**2) - (total_speed**2))
        
        force_scale = (total_speed**2) * rho * 5.0
        lift = solver.lift * force_scale
        drag = solver.drag * force_scale
        
        weight = abs(lift)
        thrust = abs(drag)
        efficiency = abs(lift) / abs(drag) if abs(drag) > 1e-4 else 0.0
        
        hud_bg = pygame.Surface((340, 240))
        hud_bg.set_alpha(180)
        hud_bg.fill((0, 0, 0))
        screen.blit(hud_bg, (10, 10))
        
        # Draw Output
        screen.blit(font.render(f"Airfoil: {current_airfoil} | AoA: {aoa:.1f}°", True, (255, 200, 100)), (20, 20))
        screen.blit(font.render(f"Speed (Wind+Craft): {total_speed:.1f} m/s", True, (255, 200, 200)), (20, 45))
        
        screen.blit(font.render(f"Max Velocity: {max_vel:.2f} m/s", True, (255, 85, 85)), (20, 75))
        screen.blit(font.render(f"Dynamic Pressure: {p_dyn:.2f} Pa", True, (85, 170, 255)), (20, 100))
        
        screen.blit(font.render(f"Lift Force (L): {lift:.2f} N", True, (85, 255, 85)), (20, 130))
        screen.blit(font.render(f"Drag Force (D): {drag:.2f} N", True, (255, 170, 0)), (20, 155))
        
        screen.blit(font.render(f"Req. Weight (W=L): {weight:.2f} N", True, (200, 200, 200)), (20, 185))
        screen.blit(font.render(f"Req. Thrust (T=D): {thrust:.2f} N", True, (255, 120, 0)), (20, 210))
        
        # Calculate & Output efficiency 
        eff_color = (100, 255, 100) if efficiency > 1.5 else (200, 200, 200)
        if efficiency < 0.5: eff_color = (255, 100, 100)
        screen.blit(big_font.render(f"L/D Efficiency: {efficiency:.2f}", True, eff_color), (screen.get_width() - 250, screen.get_height() - 40))
        
        # Draw Input Box
        color = pygame.Color('lightskyblue3') if input_active else pygame.Color('gray15')
        pygame.draw.rect(screen, color, input_rect, 2)
        screen.blit(font.render(f"NACA: {user_text}", True, (255, 255, 255)), (input_rect.x + 5, input_rect.y + 8))
        
        # Draw instructions on the bottom
        text_inst1 = font.render("Draw: L-Click | Erase: R-Click | 'C': Clear | '1-7': Presets | L/R Arrows: Speed | U/D Arrows: AoA", True, (200, 200, 200))
        text_inst2 = font.render("NACA Mod: Q/A (Camber) | W/S (Pos) | E/D (Thickness)", True, (200, 200, 200))
        screen.blit(text_inst1, (10, height - 45))
        screen.blit(text_inst2, (10, height - 25))

        pygame.display.flip()
        dt = clock.tick(60) 
        pygame.display.set_caption(f"Virtual Wind Tunnel - Aircraft Efficiency | FPS: {clock.get_fps():.1f}")

    pygame.quit()
    sys.exit()

if __name__ == '__main__':
    run()

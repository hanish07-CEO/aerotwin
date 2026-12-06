"""
AeroTwin — Role A (Physics Core)
Week 1 Mathematical Modeling: 2D Heat Equation Specification & Standalone FD Reference.

Governing PDE:
    dT/dt = alpha * Laplacian(T)
    Laplacian(T) = d^2T/dx^2 + d^2T/dy^2
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HeatPDEConfig:
    dimension: str = "2d"
    alpha: float = 0.018           # Thermal diffusivity (m^2/s)
    length_x: float = 1      # Blade chord length Lx (m)
    length_y: float = 1      # Spanwise section Ly (m)
    length_z: float = 0.2                 # Blade thickness Lz (m, 3D mode)
    duration: float = 10     # Transient time horizon (s)
    t_hot: float = 1250            # Hot gas leading-edge boundary (K)
    t_cool: float = 420          # Cooled trailing/root boundary (K)
    t_init: float = 520          # Initial blade temperature (K)
    grid_size: int = 22      # FD grid points per spatial axis
    num_frames: int = 12    # Recorded time snapshots
    sensor_count: int = 18
    noise_std: float = 6
    seed: int = 42


def check_ftcs_stability(alpha: float, dx: float, dy: float, dt: float) -> Tuple[float, bool]:
    """Check explicit 2D FTCS stability condition: Fo_2D = alpha * dt * (1/dx^2 + 1/dy^2) <= 0.5."""
    fourier_number = alpha * dt * (1.0 / (dx ** 2) + 1.0 / (dy ** 2))
    return fourier_number, fourier_number <= 0.5


def leading_edge_profile(y_norm: np.ndarray, t_hot: float, t_cool: float) -> np.ndarray:
    """Mid-span hot-gas impingement profile along the leading edge (x = 0)."""
    profile = 0.72 + 0.28 * np.exp(-((y_norm - 0.5) / 0.28) ** 2)
    return t_cool + (t_hot - t_cool) * profile


def boundary_temp_array(x: np.ndarray, y: np.ndarray, cfg: HeatPDEConfig) -> np.ndarray:
    """Vectorized Dirichlet boundary temperature evaluation for BC collocation points."""
    x_norm = np.clip(x / max(cfg.length_x, 1e-8), 0.0, 1.0)
    y_norm = np.clip(y / max(cfg.length_y, 1e-8), 0.0, 1.0)
    out = cfg.t_cool + 0.35 * (cfg.t_hot - cfg.t_cool) * np.exp(-3.2 * x_norm)
    out = np.where(x_norm <= 1e-6, leading_edge_profile(y_norm, cfg.t_hot, cfg.t_cool), out)
    out = np.where(x_norm >= 1.0 - 1e-6, cfg.t_cool, out)
    return out


def apply_boundary_conditions(grid: np.ndarray, t_hot: float, t_cool: float) -> None:
    """Apply Dirichlet boundary conditions in-place to a 2D [ny, nx] temperature grid."""
    ny, nx = grid.shape
    x_norm = np.linspace(0.0, 1.0, nx)
    y_norm = np.linspace(0.0, 1.0, ny)

    edge_decay = t_cool + 0.35 * (t_hot - t_cool) * np.exp(-3.2 * x_norm)
    grid[0, :] = edge_decay
    grid[-1, :] = edge_decay
    grid[:, 0] = leading_edge_profile(y_norm, t_hot, t_cool)
    grid[:, -1] = t_cool


def generate_reference_dataset(cfg: HeatPDEConfig) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Standalone 2D FD reference solver matching Role B's sensor CSV contract,
    so Role A scripts run out-of-the-box before or after integrating Role B's data.
    """
    nx = ny = cfg.grid_size
    dx = cfg.length_x / (nx - 1)
    dy = cfg.length_y / (ny - 1)

    inv_sq_sum = 1.0 / (dx ** 2) + 1.0 / (dy ** 2)
    safe_dt = 0.38 / max(cfg.alpha * inv_sq_sum, 1e-12)
    total_steps = max(cfg.num_frames - 1, int(np.ceil(cfg.duration / safe_dt)))
    dt = cfg.duration / total_steps
    fo, stable = check_ftcs_stability(cfg.alpha, dx, dy, dt)
    assert stable, f"Unstable explicit step: Fo={fo:.4f} > 0.5"

    T = np.full((ny, nx), cfg.t_init, dtype=np.float64)
    apply_boundary_conditions(T, cfg.t_hot, cfg.t_cool)

    capture_steps = set(np.round(np.linspace(0, total_steps, cfg.num_frames)).astype(int).tolist())
    frames, times = [], []

    if 0 in capture_steps:
        frames.append(T.copy())
        times.append(0.0)

    for step in range(1, total_steps + 1):
        lap_x = (T[1:-1, 2:] - 2.0 * T[1:-1, 1:-1] + T[1:-1, :-2]) / (dx ** 2)
        lap_y = (T[2:, 1:-1] - 2.0 * T[1:-1, 1:-1] + T[:-2, 1:-1]) / (dy ** 2)
        T[1:-1, 1:-1] = T[1:-1, 1:-1] + cfg.alpha * dt * (lap_x + lap_y)
        apply_boundary_conditions(T, cfg.t_hot, cfg.t_cool)

        if step in capture_steps:
            frames.append(T.copy())
            times.append(step * dt)

    frames_arr = np.stack(frames, axis=0)
    times_arr = np.array(times, dtype=np.float64)

    rng = np.random.default_rng(cfg.seed)
    chosen_cells = rng.choice(nx * ny, size=min(cfg.sensor_count, nx * ny), replace=False)

    rows = []
    for s_idx, flat_idx in enumerate(chosen_cells):
        iy, ix = divmod(int(flat_idx), nx)
        x_val, y_val = ix * dx, iy * dy
        z_val = float(rng.uniform(0.0, cfg.length_z))
        sensor_id = f"TC-{s_idx + 1:02d}"
        for f_idx, t_val in enumerate(times_arr):
            t_true = float(frames_arr[f_idx, iy, ix])
            t_obs = t_true + float(rng.normal(0.0, cfg.noise_std))
            row = {
                "sensor_id": sensor_id,
                "x": x_val,
                "y": y_val,
                "t": float(t_val),
                "T_true": t_true,
                "T_obs": t_obs,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    grid_bundle = {
        "frames": frames_arr,
        "times": times_arr,
        "x": np.linspace(0.0, cfg.length_x, nx),
        "y": np.linspace(0.0, cfg.length_y, ny),
    }
    return df, grid_bundle

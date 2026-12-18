"""2D heat equation u_t = alpha * (u_xx + u_yy) on any shape, explicit finite differences.

The shape is given as a boolean mask on a square grid (same spacing dx in x and y):
- mask True  -> a point inside the shape; its temperature is updated each step.
- mask False -> a point outside; its temperature is held fixed (the boundary condition).
"""
import numpy as np


def stability_ratio(alpha, dx, dt):
    """r = alpha * dt / dx^2. In 2D the scheme is stable only if r <= 0.25 (in 1D it is 0.5)."""
    r = alpha * dt / dx**2
    if r > 0.25:
        raise ValueError(f"Unstable: r = {r:.3f} > 0.25. Reduce dt or increase dx.")
    return r


def stable_dt(alpha, dx, safety=0.9):
    """Largest stable time step, times a safety factor below 1."""
    return safety * 0.25 * dx**2 / alpha


def step(u, mask, r):
    """One time step. Returns a new array; points outside the mask keep their value."""
    lap = np.zeros_like(u)
    # Five-point stencil: up + down + left + right - 4 * centre (edge rows and columns are skipped).
    lap[1:-1, 1:-1] = u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4 * u[1:-1, 1:-1]
    return np.where(mask, u + r * lap, u)


def solve(u0, mask, alpha, dx, dt, steps):
    """Run `steps` time steps from u0. Returns the final temperature field."""
    u0 = np.asarray(u0, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if u0.shape != mask.shape:
        raise ValueError(f"u0 shape {u0.shape} does not match mask shape {mask.shape}")
    if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("mask must be False on the outer edge of the grid")
    r = stability_ratio(alpha, dx, dt)
    u = u0.copy()
    for _ in range(steps):
        u = step(u, mask, r)
    return u

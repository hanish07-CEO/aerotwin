"""Heating of the blade section: the blade starts cold and its surface is held at the hot-gas
temperature. Uses the 2D solver in solver/heat2d.py on the NACA 0012 shape from geometry/blade.py.

Temperatures are scaled: 0 = starting (cold) temperature, 1 = hot-gas temperature.
Run: python -m solver.blade_heat
"""
import numpy as np

from geometry.blade import contains, thickness
from solver.heat2d import solve, stable_dt


def blade_grid(nx=201, chord=1.0, t=0.12):
    """Square grid around the blade and the mask of grid points inside it.

    Returns (X, Y, mask, dx). There is at least one row/column of outside points on each side,
    so every inside point has four neighbours.
    """
    if nx < 3:
        raise ValueError(f"nx must be at least 3, got {nx}")
    dx = chord / (nx - 1)
    half = thickness(np.linspace(0.0, 1.0, 2001), t).max() * chord
    ny_half = int(np.ceil(half / dx)) + 1
    xs = np.arange(-1, nx + 1) * dx  # one extra column before x=0 and after x=chord
    ys = np.arange(-ny_half, ny_half + 1) * dx  # symmetric about y=0
    X, Y = np.meshgrid(xs, ys)  # rows = y, columns = x
    mask = contains(np.column_stack([X.ravel(), Y.ravel()]), chord, t).reshape(X.shape)
    mask &= (X > 0) & (X < chord)  # the leading and trailing edge points are on the surface
    return X, Y, mask, dx


def heat_blade(t_end, alpha=1e-3, nx=201, chord=1.0, t=0.12, t_surface=1.0, t_start=0.0):
    """Temperature field after t_end. Returns (X, Y, mask, u)."""
    X, Y, mask, dx = blade_grid(nx, chord, t)
    dt_max = stable_dt(alpha, dx)
    steps = max(1, int(np.ceil(t_end / dt_max)))
    dt = t_end / steps  # same number of steps lands exactly on t_end
    u0 = np.where(mask, t_start, t_surface)
    return X, Y, mask, solve(u0, mask, alpha, dx, dt, steps)


if __name__ == "__main__":
    for t_end in (0.5, 2.0, 5.0):
        X, Y, mask, u = heat_blade(t_end)
        inside = u[mask]
        print(f"t = {t_end:>4}: {mask.sum()} inside points, "
              f"mean {inside.mean():.3f}, coldest {inside.min():.3f}")

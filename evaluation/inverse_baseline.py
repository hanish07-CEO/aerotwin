"""Classical baseline for the inverse problem: fit alpha so the solver matches the readings.

Any PINN that recovers alpha should do about as well as this. It also shows that the
data really contains enough information to identify alpha.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from solver.heat1d import vectorized_solver


def solver_at_readings(df, alpha, n_points=101):
    """Run the solver with this alpha and return its temperature at each reading's (x, t)."""
    x_grid = np.linspace(0.0, 1.0, n_points)
    dx = x_grid[1] - x_grid[0]
    max_dt = 0.4 * dx**2 / alpha  # keeps the stability ratio at 0.4

    u = np.sin(np.pi * x_grid)
    snapshots, t_prev = {}, 0.0
    for t in sorted(df["t"].unique()):
        gap = t - t_prev
        if gap > 0:
            steps = max(1, int(np.ceil(gap / max_dt)))
            u = vectorized_solver(u, alpha, dx, gap / steps, steps)
        snapshots[t] = u.copy()
        t_prev = t

    idx = np.round(df["x"].to_numpy() / dx).astype(int)
    return np.array([snapshots[t][i] for t, i in zip(df["t"], idx)])


def fit_alpha(df, bounds=(1e-3, 0.1)):
    """Find the alpha that minimises the squared error between solver and readings."""
    readings = df["temperature"].to_numpy()

    def loss(alpha):
        return float(np.sum((solver_at_readings(df, alpha) - readings) ** 2))

    result = minimize_scalar(loss, bounds=bounds, method="bounded", options={"xatol": 1e-8})
    return float(result.x)

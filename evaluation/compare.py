"""Compare any model against the finite-difference solver (the ground truth)."""
import numpy as np

from evaluation.metrics import max_abs_error, relative_l2, rmse
from solver.heat1d import vectorized_solver


def solver_reference(alpha=0.01, n_points=101, t_end=1.0, steps_per_snapshot=10):
    """Run the solver and return flat arrays x, t, T over the whole space-time grid."""
    x = np.linspace(0.0, 1.0, n_points)
    dx = x[1] - x[0]
    steps = int(np.ceil(t_end / (0.4 * dx**2 / alpha)))
    dt = t_end / steps

    u = np.sin(np.pi * x)
    xs, ts, temps = [x], [np.zeros_like(x)], [u.copy()]
    for k in range(1, steps // steps_per_snapshot + 1):
        u = vectorized_solver(u, alpha, dx, dt, steps_per_snapshot)
        xs.append(x)
        ts.append(np.full_like(x, k * steps_per_snapshot * dt))
        temps.append(u.copy())
    return np.concatenate(xs), np.concatenate(ts), np.concatenate(temps)


def compare_to_solver(predict, **solver_kwargs):
    """Score a model.

    `predict(x, t)` takes two 1D arrays of equal length and returns the
    predicted temperature at each (x, t) pair, as an array of that length.
    Returns a dict with rmse, max_abs_error and relative_l2.
    """
    x, t, true = solver_reference(**solver_kwargs)
    pred = np.asarray(predict(x, t), dtype=float)
    return {
        "rmse": rmse(pred, true),
        "max_abs_error": max_abs_error(pred, true),
        "relative_l2": relative_l2(pred, true),
    }

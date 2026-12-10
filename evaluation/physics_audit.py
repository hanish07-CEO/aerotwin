"""Physics audit: does a model obey the 1D heat equation T_t = alpha * T_xx?

Works on any function predict(x, t) that takes two 1D arrays of equal length and
returns the temperature at each (x, t) pair. Derivatives are estimated with
central finite differences, so no deep-learning library is needed.

The default step size (0.01) is deliberately not tiny, so that models running in
float32 are not swamped by rounding error.
"""
import numpy as np


def pde_residual(predict, x, t, alpha=0.01, hx=1e-2, ht=1e-2):
    """Residual f = T_t - alpha * T_xx at each point. f = 0 means the PDE holds exactly.

    Points must satisfy hx <= x <= 1 - hx and t >= ht so the stencil stays inside the domain.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    centre = np.asarray(predict(x, t), dtype=float)
    t_plus = np.asarray(predict(x, t + ht), dtype=float)
    t_minus = np.asarray(predict(x, t - ht), dtype=float)
    x_plus = np.asarray(predict(x + hx, t), dtype=float)
    x_minus = np.asarray(predict(x - hx, t), dtype=float)

    dT_dt = (t_plus - t_minus) / (2 * ht)
    d2T_dx2 = (x_plus - 2 * centre + x_minus) / hx**2
    return dT_dt - alpha * d2T_dx2


def audit_pde(predict, alpha=0.01, n_points=2000, t_end=1.0, seed=0, hx=1e-2, ht=1e-2):
    """Check the PDE at random points spread over the whole domain.

    The points ignore where the training data was, so this also tests regions with no sensors.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(hx, 1.0 - hx, n_points)
    t = rng.uniform(ht, t_end - ht, n_points)
    f = pde_residual(predict, x, t, alpha, hx, ht)
    return {
        "rms_residual": float(np.sqrt(np.mean(f**2))),
        "max_abs_residual": float(np.max(np.abs(f))),
        "mean_abs_residual": float(np.mean(np.abs(f))),
    }


def initial_condition_error(predict, n_points=201):
    """RMS error at t = 0 against the initial condition T(x, 0) = sin(pi x)."""
    x = np.linspace(0.0, 1.0, n_points)
    pred = np.asarray(predict(x, np.zeros_like(x)), dtype=float)
    return float(np.sqrt(np.mean((pred - np.sin(np.pi * x)) ** 2)))


def boundary_error(predict, t_end=1.0, n_points=201):
    """Largest |T| at the two ends (x = 0 and x = 1), which should stay at 0."""
    t = np.linspace(0.0, t_end, n_points)
    left = np.asarray(predict(np.zeros_like(t), t), dtype=float)
    right = np.asarray(predict(np.ones_like(t), t), dtype=float)
    return float(max(np.max(np.abs(left)), np.max(np.abs(right))))


def full_audit(predict, alpha=0.01, **kwargs):
    """PDE residual, initial-condition error and boundary error in one dictionary.

    Passing the PDE check alone is not enough: T = 0 and T = 0.5 both satisfy the
    equation. The initial and boundary errors are what pin down the right solution.
    """
    result = audit_pde(predict, alpha=alpha, **kwargs)
    result["initial_condition_rmse"] = initial_condition_error(predict)
    result["boundary_max_abs"] = boundary_error(predict)
    return result

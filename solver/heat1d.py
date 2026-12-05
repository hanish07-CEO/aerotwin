"""1D heat equation u_t = alpha * u_xx, explicit finite differences (FTCS).

Both ends are held at fixed temperatures (the first and last values of u0).
"""
import time

import numpy as np


def _stability_ratio(alpha, dx, dt):
    r = alpha * dt / dx**2
    if r > 0.5:
        raise ValueError(f"Unstable: r = {r:.3f} > 0.5. Reduce dt or increase dx.")
    return r


def loop_solver(u0, alpha, dx, dt, steps):
    """Solve with plain Python loops. Returns temperature after `steps` steps."""
    r = _stability_ratio(alpha, dx, dt)
    u = np.array(u0, dtype=float)
    for _ in range(steps):
        new = u.copy()
        for i in range(1, len(u) - 1):
            new[i] = u[i] + r * (u[i + 1] - 2 * u[i] + u[i - 1])
        u = new
    return u


def vectorized_solver(u0, alpha, dx, dt, steps):
    """Same scheme using NumPy slicing."""
    r = _stability_ratio(alpha, dx, dt)
    u = np.array(u0, dtype=float)
    for _ in range(steps):
        # The right side is fully computed before it is assigned.
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
    return u


if __name__ == "__main__":
    alpha, n, t_end = 0.01, 101, 1.0
    x = np.linspace(0.0, 1.0, n)
    dx = x[1] - x[0]
    steps = int(np.ceil(t_end / (0.4 * dx**2 / alpha)))
    dt = t_end / steps
    u0 = np.sin(np.pi * x)
    exact = np.exp(-alpha * np.pi**2 * t_end) * u0

    for solver in (loop_solver, vectorized_solver):
        start = time.perf_counter()
        u = solver(u0, alpha, dx, dt, steps)
        elapsed = time.perf_counter() - start
        print(f"{solver.__name__}: {elapsed:.4f} s, max error {np.abs(u - exact).max():.2e}")

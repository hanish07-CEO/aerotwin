import numpy as np
import pytest

from solver.heat1d import loop_solver, vectorized_solver


def setup_case():
    x = np.linspace(0.0, 1.0, 51)
    dx = x[1] - x[0]
    alpha = 0.01
    dt = 0.4 * dx**2 / alpha
    return np.sin(np.pi * x), alpha, dx, dt


def test_matches_exact_solution():
    u0, alpha, dx, dt = setup_case()
    steps = 100
    exact = np.exp(-alpha * np.pi**2 * dt * steps) * u0
    np.testing.assert_allclose(vectorized_solver(u0, alpha, dx, dt, steps), exact, atol=1e-3)


def test_both_solvers_agree():
    u0, alpha, dx, dt = setup_case()
    np.testing.assert_allclose(
        loop_solver(u0, alpha, dx, dt, 100), vectorized_solver(u0, alpha, dx, dt, 100)
    )


def test_unstable_step_is_rejected():
    u0, alpha, dx, _ = setup_case()
    with pytest.raises(ValueError):
        vectorized_solver(u0, alpha, dx, dx**2 / alpha, 1)

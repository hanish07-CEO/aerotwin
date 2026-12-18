import numpy as np
import pytest

from solver.heat2d import solve, stability_ratio, stable_dt


def square_case(n=41):
    """Unit square, edges held at 0, start from sin(pi x) sin(pi y)."""
    xs = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(xs, xs)
    dx = xs[1] - xs[0]
    mask = np.zeros_like(X, dtype=bool)
    mask[1:-1, 1:-1] = True
    return np.sin(np.pi * X) * np.sin(np.pi * Y), mask, dx


def test_matches_exact_solution_on_square():
    u0, mask, dx = square_case()
    alpha = 0.01
    dt = stable_dt(alpha, dx)
    steps = 200
    exact = np.exp(-2 * alpha * np.pi**2 * dt * steps) * u0
    np.testing.assert_allclose(solve(u0, mask, alpha, dx, dt, steps), exact, atol=1e-3)


def test_error_shrinks_on_finer_grid():
    alpha, t_end = 0.01, 0.5
    errors = []
    for n in (21, 41):
        u0, mask, dx = square_case(n)
        steps = int(np.ceil(t_end / stable_dt(alpha, dx)))
        u = solve(u0, mask, alpha, dx, t_end / steps, steps)
        errors.append(np.abs(u - np.exp(-2 * alpha * np.pi**2 * t_end) * u0).max())
    assert errors[1] < errors[0] / 3  # second-order in space: halving dx cuts error about 4x


def test_unstable_step_is_rejected():
    with pytest.raises(ValueError):
        stability_ratio(alpha=1.0, dx=0.1, dt=0.003)  # r = 0.3


def test_limit_step_is_accepted():
    assert stability_ratio(alpha=1.0, dx=0.1, dt=0.0025) == pytest.approx(0.25)


def test_outside_points_are_held_fixed():
    u0, mask, dx = square_case()
    u0[~mask] = 7.0
    u = solve(u0, mask, 0.01, dx, stable_dt(0.01, dx), 50)
    assert np.all(u[~mask] == 7.0)


def test_uniform_field_stays_uniform():
    _, mask, dx = square_case()
    u = solve(np.full(mask.shape, 3.0), mask, 0.01, dx, stable_dt(0.01, dx), 50)
    np.testing.assert_allclose(u, 3.0)


def test_no_new_hot_or_cold_spots():
    rng = np.random.default_rng(0)
    _, mask, dx = square_case()
    u0 = rng.uniform(-1.0, 2.0, mask.shape)
    u = solve(u0, mask, 0.01, dx, stable_dt(0.01, dx), 30)
    assert u.min() >= u0.min() - 1e-12 and u.max() <= u0.max() + 1e-12


def test_zero_steps_returns_a_copy():
    u0, mask, dx = square_case()
    u = solve(u0, mask, 0.01, dx, stable_dt(0.01, dx), 0)
    np.testing.assert_array_equal(u, u0)
    assert u is not u0


def test_shape_mismatch_is_rejected():
    u0, mask, dx = square_case()
    with pytest.raises(ValueError):
        solve(u0[:-1], mask, 0.01, dx, stable_dt(0.01, dx), 1)


def test_mask_on_grid_edge_is_rejected():
    u0, mask, dx = square_case()
    mask[0, 5] = True
    with pytest.raises(ValueError):
        solve(u0, mask, 0.01, dx, stable_dt(0.01, dx), 1)

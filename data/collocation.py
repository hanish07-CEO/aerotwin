"""Training points for a physics-informed network on the 1D heat equation.

Every function returns points as an array of shape (n, 2). Column 0 is x, column 1 is t,
so the array can be fed straight into a network (np.float32 or torch.from_numpy both work).

Three kinds of point are needed:
  collocation  random points inside the domain, where T_t = alpha * T_xx is enforced
  boundary     points on the two ends (x = 0 and x = 1), where T must be 0
  initial      points at t = 0, where T must equal sin(pi x)
"""
import numpy as np


def _check_count(n):
    if int(n) != n or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    return int(n)


def sample_collocation(n, t_end=1.0, seed=0):
    """n random (x, t) points with 0 <= x <= 1 and 0 <= t <= t_end."""
    n = _check_count(n)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    t = rng.uniform(0.0, t_end, n)
    return np.column_stack([x, t])


def sample_boundary(n, t_end=1.0, seed=0):
    """n points alternating between the left end (x = 0) and the right end (x = 1).

    Returns (points, targets). The target temperature at both ends is 0.
    """
    n = _check_count(n)
    rng = np.random.default_rng(seed)
    x = (np.arange(n) % 2).astype(float)  # 0, 1, 0, 1, ...
    t = rng.uniform(0.0, t_end, n)
    return np.column_stack([x, t]), np.zeros(n)


def sample_initial(n, seed=0):
    """n points at t = 0. Returns (points, targets) with target sin(pi x)."""
    n = _check_count(n)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    points = np.column_stack([x, np.zeros(n)])
    return points, np.sin(np.pi * x)


def make_training_set(n_collocation=10000, n_boundary=200, n_initial=200, t_end=1.0, seed=0):
    """All three groups in one dictionary. Each group gets its own seed so the draws differ."""
    boundary_points, boundary_targets = sample_boundary(n_boundary, t_end, seed + 1)
    initial_points, initial_targets = sample_initial(n_initial, seed + 2)
    return {
        "collocation": sample_collocation(n_collocation, t_end, seed),
        "boundary": boundary_points,
        "boundary_targets": boundary_targets,
        "initial": initial_points,
        "initial_targets": initial_targets,
    }

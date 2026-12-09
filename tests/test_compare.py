import numpy as np

from evaluation.compare import compare_to_solver, solver_reference


def exact(x, t, alpha=0.01):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)


def test_reference_shapes_match():
    x, t, temp = solver_reference()
    assert x.shape == t.shape == temp.shape


def test_exact_solution_scores_almost_perfectly():
    scores = compare_to_solver(exact)
    assert scores["relative_l2"] < 1e-3
    assert scores["rmse"] < 1e-4


def test_zero_model_scores_badly():
    scores = compare_to_solver(lambda x, t: np.zeros_like(x))
    assert abs(scores["relative_l2"] - 1.0) < 1e-9


def test_model_that_ignores_cooling_is_worse_than_exact():
    no_cooling = compare_to_solver(lambda x, t: np.sin(np.pi * x))
    assert no_cooling["rmse"] > compare_to_solver(exact)["rmse"]

import numpy as np

from evaluation.physics_audit import (
    audit_pde,
    boundary_error,
    full_audit,
    initial_condition_error,
    pde_residual,
)

ALPHA = 0.01


def exact(x, t):
    return np.exp(-ALPHA * np.pi**2 * t) * np.sin(np.pi * x)


def test_exact_solution_has_tiny_residual():
    assert audit_pde(exact)["rms_residual"] < 1e-5


def test_wrong_diffusivity_is_detected():
    wrong = lambda x, t: np.exp(-2 * ALPHA * np.pi**2 * t) * np.sin(np.pi * x)
    assert audit_pde(wrong)["rms_residual"] > 100 * audit_pde(exact)["rms_residual"]


def test_model_that_never_cools_is_detected():
    no_cooling = lambda x, t: np.sin(np.pi * x)
    # residual is alpha * pi^2 * sin(pi x), whose RMS is alpha * pi^2 / sqrt(2) = about 0.07
    assert audit_pde(no_cooling)["rms_residual"] > 0.05


def test_zero_model_passes_pde_but_fails_initial_condition():
    zero = lambda x, t: np.zeros_like(x)
    result = full_audit(zero)
    assert result["rms_residual"] == 0.0
    # exact value is 1/sqrt(2) = 0.7071; the 201-point average is within 0.005 of it
    assert abs(result["initial_condition_rmse"] - 1 / np.sqrt(2)) < 5e-3


def test_constant_offset_passes_pde_but_fails_boundary():
    shifted = lambda x, t: exact(x, t) + 0.5
    result = full_audit(shifted)
    assert result["rms_residual"] < 1e-5
    assert abs(result["boundary_max_abs"] - 0.5) < 1e-6


def test_exact_solution_passes_all_three_checks():
    result = full_audit(exact)
    assert result["rms_residual"] < 1e-5
    assert result["initial_condition_rmse"] < 1e-12
    assert result["boundary_max_abs"] < 1e-12


def test_float32_model_is_still_audited_sensibly():
    def exact32(x, t):
        return exact(x, t).astype(np.float32)

    assert audit_pde(exact32)["rms_residual"] < 1e-3


def test_same_seed_gives_same_result():
    assert audit_pde(exact, seed=3) == audit_pde(exact, seed=3)


def test_residual_returns_one_value_per_point():
    x = np.array([0.2, 0.5, 0.8])
    t = np.array([0.1, 0.4, 0.9])
    assert pde_residual(exact, x, t).shape == (3,)


def test_initial_and_boundary_helpers_on_exact_solution():
    assert initial_condition_error(exact) < 1e-12
    assert boundary_error(exact) < 1e-12

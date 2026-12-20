"""Unit tests for 2D heat equation derivatives and PDE residual physics."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from physics.derivatives import compute_heat_derivatives
from physics.heat_equation import (
    evaluate_heat_pde_residual_from_tensors,
    manufactured_heat_solution,
)


def test_autograd_derivatives_match_analytical() -> None:
    """Verify autograd dT/dt, dT/dx, dT/dy, d2T/dx2, d2T/dy2 against exact calculus."""
    alpha = 0.08
    x = torch.linspace(0.1, 0.9, 12, dtype=torch.float64, requires_grad=True).unsqueeze(1)
    y = torch.linspace(0.15, 0.85, 12, dtype=torch.float64, requires_grad=True).unsqueeze(1)
    t = torch.linspace(0.05, 0.95, 12, dtype=torch.float64, requires_grad=True).unsqueeze(1)

    T = manufactured_heat_solution(x, y, t, alpha=alpha)
    derivs = compute_heat_derivatives(T, x, y, t)

    pi = torch.pi
    exp_term = torch.exp(-2.0 * (pi**2) * alpha * t)
    sin_x = torch.sin(pi * x)
    cos_x = torch.cos(pi * x)
    sin_y = torch.sin(pi * y)
    cos_y = torch.cos(pi * y)

    exact_dT_dt = -2.0 * (pi**2) * alpha * exp_term * sin_x * sin_y
    exact_dT_dx = pi * exp_term * cos_x * sin_y
    exact_dT_dy = pi * exp_term * sin_x * cos_y
    exact_d2T_dx2 = -(pi**2) * exp_term * sin_x * sin_y
    exact_d2T_dy2 = -(pi**2) * exp_term * sin_x * sin_y

    assert torch.allclose(derivs["dT_dt"], exact_dT_dt, atol=1e-10)
    assert torch.allclose(derivs["dT_dx"], exact_dT_dx, atol=1e-10)
    assert torch.allclose(derivs["dT_dy"], exact_dT_dy, atol=1e-10)
    assert torch.allclose(derivs["d2T_dx2"], exact_d2T_dx2, atol=1e-10)
    assert torch.allclose(derivs["d2T_dy2"], exact_d2T_dy2, atol=1e-10)


def test_manufactured_solution_pde_residual_is_zero() -> None:
    """Confirm PDE residual vanishes for exact analytical heat-equation solution."""
    alpha = 0.05
    x = torch.rand((32, 1), dtype=torch.float64, requires_grad=True)
    y = torch.rand((32, 1), dtype=torch.float64, requires_grad=True)
    t = torch.rand((32, 1), dtype=torch.float64, requires_grad=True)

    T = manufactured_heat_solution(x, y, t, alpha=alpha)
    residual = evaluate_heat_pde_residual_from_tensors(T, x, y, t, alpha=alpha, heat_source_q=0.0)

    assert torch.isfinite(residual).all()
    assert torch.max(torch.abs(residual)).item() < 1e-10

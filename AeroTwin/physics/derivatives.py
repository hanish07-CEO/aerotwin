"""Automatic differentiation utilities for 2D transient heat transfer PINNs."""

from __future__ import annotations

from typing import Dict

import torch


def compute_gradient(output: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
    """Compute d(output)/d(wrt) preserving the computation graph for higher-order derivatives."""
    grad = torch.autograd.grad(
        outputs=output,
        inputs=wrt,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
        allow_unused=False,
    )[0]
    return grad


def compute_heat_derivatives(
    T: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute all first-order and second-order partial derivatives of T(x, y, t).

    Returns dictionary containing:
        dT_dt, dT_dx, dT_dy, d2T_dx2, d2T_dy2
    """
    if not (x.requires_grad and y.requires_grad and t.requires_grad):
        raise ValueError("Input tensors x, y, t must have requires_grad=True for autograd.")

    dT_dt = compute_gradient(T, t)
    dT_dx = compute_gradient(T, x)
    dT_dy = compute_gradient(T, y)

    d2T_dx2 = compute_gradient(dT_dx, x)
    d2T_dy2 = compute_gradient(dT_dy, y)

    return {
        "dT_dt": dT_dt,
        "dT_dx": dT_dx,
        "dT_dy": dT_dy,
        "d2T_dx2": d2T_dx2,
        "d2T_dy2": d2T_dy2,
    }

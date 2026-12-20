"""2D transient heat conduction PDE residual formulation."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Union

import torch

from physics.derivatives import compute_heat_derivatives


HeatSourceFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def compute_pde_residual(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    alpha: Union[float, torch.Tensor],
    heat_source_q: Union[float, torch.Tensor, HeatSourceFn] = 0.0,
) -> Dict[str, torch.Tensor]:
    """Compute the 2D transient heat equation residual at (x, y, t):

        Residual = dT/dt - alpha * (d^2T/dx^2 + d^2T/dy^2) - Q

    Returns dictionary with residual, predicted T, and all autograd derivatives.
    """
    x_req = x if x.requires_grad else x.clone().detach().requires_grad_(True)
    y_req = y if y.requires_grad else y.clone().detach().requires_grad_(True)
    t_req = t if t.requires_grad else t.clone().detach().requires_grad_(True)

    T_pred = model(x_req, y_req, t_req)
    derivs = compute_heat_derivatives(T_pred, x_req, y_req, t_req)

    if callable(heat_source_q):
        q_val = heat_source_q(x_req, y_req, t_req)
    elif isinstance(heat_source_q, torch.Tensor):
        q_val = heat_source_q
    else:
        q_val = torch.tensor(float(heat_source_q), dtype=T_pred.dtype, device=T_pred.device)

    laplacian = derivs["d2T_dx2"] + derivs["d2T_dy2"]
    residual = derivs["dT_dt"] - alpha * laplacian - q_val

    return {
        "T": T_pred,
        "residual": residual,
        "laplacian": laplacian,
        **derivs,
    }


def evaluate_heat_pde_residual_from_tensors(
    T_pred: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    alpha: Union[float, torch.Tensor],
    heat_source_q: float = 0.0,
) -> torch.Tensor:
    """Compute PDE residual directly given pre-evaluated T_pred(x, y, t) with active graph."""
    derivs = compute_heat_derivatives(T_pred, x, y, t)
    laplacian = derivs["d2T_dx2"] + derivs["d2T_dy2"]
    return derivs["dT_dt"] - alpha * laplacian - heat_source_q


def manufactured_heat_solution(
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Exact analytical solution to dT/dt = alpha * (d2T/dx2 + d2T/dy2) with Q=0:

        T(x, y, t) = exp(-2 * pi^2 * alpha * t) * sin(pi * x) * sin(pi * y)

    Used to verify autograd derivatives and PDE residual convergence in unit tests.
    """
    decay = torch.exp(-2.0 * (torch.pi**2) * alpha * t)
    return decay * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

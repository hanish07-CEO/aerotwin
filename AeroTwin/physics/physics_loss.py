"""Composite Physics-Informed loss functions for AeroTwin PINNs."""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn

from physics.heat_equation import compute_pde_residual
from utils.config import LossWeights


class PINNLoss(nn.Module):
    """Computes Data, Physics (PDE residual), Initial Condition, and Boundary Condition losses.

    All temperature deviations and PDE residuals are normalized by `temp_scale`
    so each loss component remains O(1) and well-conditioned during optimization.
    """

    def __init__(
        self,
        weights: Optional[LossWeights] = None,
        temp_scale: float = 650.0,
        heat_source_q: float = 0.0,
    ) -> None:
        super().__init__()
        self.weights = weights or LossWeights()
        self.temp_scale = max(float(temp_scale), 1e-6)
        self.heat_source_q = float(heat_source_q)

    def data_loss(
        self,
        model: nn.Module,
        x_data: torch.Tensor,
        y_data: torch.Tensor,
        t_data: torch.Tensor,
        T_data: torch.Tensor,
    ) -> torch.Tensor:
        T_pred = model(x_data, y_data, t_data)
        diff = (T_pred - T_data) / self.temp_scale
        return torch.mean(diff**2)

    def physics_loss(
        self,
        model: nn.Module,
        x_col: torch.Tensor,
        y_col: torch.Tensor,
        t_col: torch.Tensor,
        alpha: Union[float, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        pde_out = compute_pde_residual(
            model=model,
            x=x_col,
            y=y_col,
            t=t_col,
            alpha=alpha,
            heat_source_q=self.heat_source_q,
        )
        scaled_res = pde_out["residual"] / self.temp_scale
        return {
            "loss": torch.mean(scaled_res**2),
            "residual_raw": pde_out["residual"],
        }

    def initial_condition_loss(
        self,
        model: nn.Module,
        x_ic: torch.Tensor,
        y_ic: torch.Tensor,
        t_ic: torch.Tensor,
        T_ic: torch.Tensor,
    ) -> torch.Tensor:
        T_pred = model(x_ic, y_ic, t_ic)
        diff = (T_pred - T_ic) / self.temp_scale
        return torch.mean(diff**2)

    def boundary_condition_loss(
        self,
        model: nn.Module,
        x_bc: torch.Tensor,
        y_bc: torch.Tensor,
        t_bc: torch.Tensor,
        T_bc: torch.Tensor,
    ) -> torch.Tensor:
        T_pred = model(x_bc, y_bc, t_bc)
        diff = (T_pred - T_bc) / self.temp_scale
        return torch.mean(diff**2)

    def forward(
        self,
        model: nn.Module,
        alpha: Union[float, torch.Tensor],
        data_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        collocation_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ic_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        bc_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        l_data = self.data_loss(model, *data_batch)
        phys = self.physics_loss(model, *collocation_batch, alpha=alpha)
        l_physics = phys["loss"]
        l_initial = self.initial_condition_loss(model, *ic_batch)
        l_boundary = self.boundary_condition_loss(model, *bc_batch)

        l_total = (
            self.weights.data * l_data
            + self.weights.physics * l_physics
            + self.weights.initial * l_initial
            + self.weights.boundary * l_boundary
        )

        return {
            "total": l_total,
            "data": l_data,
            "physics": l_physics,
            "initial": l_initial,
            "boundary": l_boundary,
            "residual_raw": phys["residual_raw"],
        }

"""Module 4: Inverse PINN for estimating unknown thermal diffusivity alpha."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from models.pinn_model import ThermalPINN
from physics.heat_equation import compute_pde_residual
from utils.config import DomainConfig, PhysicsConfig


class InverseThermalPINN(ThermalPINN):
    """Inverse Physics-Informed Neural Network with learnable thermal diffusivity alpha.

    Uses log-parameterization:
        alpha = exp(log_alpha)
    where log_alpha is a trainable torch.nn.Parameter, guaranteeing alpha > 0
    throughout optimization regardless of gradient steps or sensor noise.
    """

    def __init__(
        self,
        alpha_init: float = 0.12,
        hidden_layers: Sequence[int] = (64, 64, 64, 64),
        domain: Optional[DomainConfig] = None,
        physics: Optional[PhysicsConfig] = None,
        activation: str = "tanh",
    ) -> None:
        if alpha_init <= 0.0:
            raise ValueError(f"alpha_init must be strictly positive, got {alpha_init}.")

        super().__init__(
            hidden_layers=hidden_layers,
            domain=domain,
            physics=physics,
            activation=activation,
        )
        self.alpha_init = float(alpha_init)
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(self.alpha_init), dtype=torch.float32)
        )

    @property
    def alpha(self) -> torch.Tensor:
        """Strictly positive differentiable thermal diffusivity tensor."""
        return torch.exp(self.log_alpha)

    def get_alpha_float(self) -> float:
        """Return current estimated thermal diffusivity as a Python float."""
        return float(self.alpha.detach().cpu().item())

    def evaluate_inverse_pde(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        heat_source_q: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute PDE residual using the current learnable alpha = exp(log_alpha)."""
        q_val = self.physics.heat_source_q if heat_source_q is None else heat_source_q
        return compute_pde_residual(
            model=self,
            x=x,
            y=y,
            t=t,
            alpha=self.alpha,
            heat_source_q=q_val,
        )

    def network_parameters(self):
        """Return neural network weights only (excluding log_alpha)."""
        return self.network.parameters()

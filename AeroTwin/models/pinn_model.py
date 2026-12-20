"""Module 2: Custom Physics-Informed Neural Network (PINN) built on ThermalMLP."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch

from models.mlp_model import ThermalMLP
from physics.heat_equation import compute_pde_residual
from utils.config import DomainConfig, PhysicsConfig


class ThermalPINN(ThermalMLP):
    """Physics-Informed Neural Network for 2D transient heat conduction.

    Extends ThermalMLP with automatic-differentiation PDE residual evaluation
    for known thermal diffusivity alpha and configurable heat source Q.
    """

    def __init__(
        self,
        hidden_layers: Sequence[int] = (64, 64, 64, 64),
        domain: Optional[DomainConfig] = None,
        physics: Optional[PhysicsConfig] = None,
        activation: str = "tanh",
    ) -> None:
        super().__init__(
            hidden_layers=hidden_layers,
            domain=domain,
            physics=physics,
            activation=activation,
        )

    def evaluate_pde(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor,
        alpha: Optional[float | torch.Tensor] = None,
        heat_source_q: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate predicted T, autograd partial derivatives, and PDE residual."""
        alpha_val = self.physics.alpha_true if alpha is None else alpha
        q_val = self.physics.heat_source_q if heat_source_q is None else heat_source_q
        return compute_pde_residual(
            model=self,
            x=x,
            y=y,
            t=t,
            alpha=alpha_val,
            heat_source_q=q_val,
        )

    def predict_with_residual(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        alpha: Optional[float] = None,
        device: Optional[torch.device | str] = None,
        batch_size: int = 4096,
    ) -> Dict[str, np.ndarray]:
        """Predict temperature and compute exact autograd PDE residuals over evaluation grid."""
        self.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device

        x_arr = np.asarray(x, dtype=np.float32).reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        t_arr = np.asarray(t, dtype=np.float32).reshape(-1, 1)

        preds, residuals, dT_dt_all, lap_all = [], [], [], []
        n = len(x_arr)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xt = torch.from_numpy(x_arr[start:end]).to(dev).requires_grad_(True)
            yt = torch.from_numpy(y_arr[start:end]).to(dev).requires_grad_(True)
            tt = torch.from_numpy(t_arr[start:end]).to(dev).requires_grad_(True)

            out = self.evaluate_pde(xt, yt, tt, alpha=alpha)
            preds.append(out["T"].detach().cpu().numpy())
            residuals.append(out["residual"].detach().cpu().numpy())
            dT_dt_all.append(out["dT_dt"].detach().cpu().numpy())
            lap_all.append(out["laplacian"].detach().cpu().numpy())

        return {
            "T": np.vstack(preds).reshape(-1),
            "residual": np.vstack(residuals).reshape(-1),
            "dT_dt": np.vstack(dT_dt_all).reshape(-1),
            "laplacian": np.vstack(lap_all).reshape(-1),
        }

"""Unit tests for ThermalMLP, ThermalPINN forward dimensions, and finite PDE residuals."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mlp_model import ThermalMLP
from models.pinn_model import ThermalPINN
from physics.physics_loss import PINNLoss
from utils.config import DomainConfig, PhysicsConfig


def test_mlp_forward_and_output_dimensions() -> None:
    model = ThermalMLP(hidden_layers=[32, 32], domain=DomainConfig(), physics=PhysicsConfig())
    x = torch.rand((25, 1), dtype=torch.float32)
    y = torch.rand((25, 1), dtype=torch.float32)
    t = torch.rand((25, 1), dtype=torch.float32)

    out = model(x, y, t)
    assert out.shape == (25, 1)
    assert torch.isfinite(out).all()


def test_pinn_physics_residual_and_loss_are_finite() -> None:
    domain = DomainConfig()
    physics = PhysicsConfig(alpha_true=0.05)
    model = ThermalPINN(hidden_layers=[32, 32], domain=domain, physics=physics)
    loss_fn = PINNLoss(temp_scale=650.0, heat_source_q=0.0)

    x = torch.rand((16, 1), dtype=torch.float32, requires_grad=True)
    y = torch.rand((16, 1), dtype=torch.float32, requires_grad=True)
    t = torch.rand((16, 1), dtype=torch.float32, requires_grad=True)

    pde = model.evaluate_pde(x, y, t)
    assert pde["T"].shape == (16, 1)
    assert pde["residual"].shape == (16, 1)
    assert torch.isfinite(pde["residual"]).all()

    T_target = torch.full((16, 1), 450.0, dtype=torch.float32)
    losses = loss_fn(
        model=model,
        alpha=physics.alpha_true,
        data_batch=(x.detach(), y.detach(), t.detach(), T_target),
        collocation_batch=(x, y, t),
        ic_batch=(x.detach(), y.detach(), torch.zeros_like(t.detach()), T_target),
        bc_batch=(torch.zeros_like(x.detach()), y.detach(), t.detach(), T_target),
    )
    assert torch.isfinite(losses["total"])
    assert losses["total"].item() >= 0.0

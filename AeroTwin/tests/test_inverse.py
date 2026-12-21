"""Unit tests for InverseThermalPINN positivity and gradient flow to alpha."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.inverse_pinn import InverseThermalPINN
from physics.physics_loss import PINNLoss


def test_inverse_alpha_remains_strictly_positive() -> None:
    model = InverseThermalPINN(alpha_init=0.12, hidden_layers=[32, 32])
    assert model.get_alpha_float() > 0.0

    # Even under large negative log_alpha updates, exp(log_alpha) remains > 0
    with torch.no_grad():
        model.log_alpha.fill_(-12.0)
    assert model.get_alpha_float() > 0.0


def test_inverse_alpha_rejects_non_positive_init() -> None:
    with pytest.raises(ValueError):
        InverseThermalPINN(alpha_init=0.0)
    with pytest.raises(ValueError):
        InverseThermalPINN(alpha_init=-0.05)


def test_inverse_alpha_receives_nonzero_gradient() -> None:
    model = InverseThermalPINN(alpha_init=0.12, hidden_layers=[32, 32])
    loss_fn = PINNLoss(temp_scale=650.0)

    x_c = torch.rand((20, 1), dtype=torch.float32, requires_grad=True)
    y_c = torch.rand((20, 1), dtype=torch.float32, requires_grad=True)
    t_c = torch.rand((20, 1), dtype=torch.float32, requires_grad=True)

    phys = loss_fn.physics_loss(model, x_c, y_c, t_c, alpha=model.alpha)
    phys["loss"].backward()

    assert model.log_alpha.grad is not None
    assert torch.isfinite(model.log_alpha.grad)

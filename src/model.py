"""
AeroTwin — Role A (Physics Core)
Weeks 1–3 Neural Architectures:
- HeatMLP (Week 1 Baseline & Week 2 Forward PINN backbone)
- InverseHeatPINN (Week 3 Inverse Discovery with trainable diffusivity alpha = exp(log_alpha))
"""

import math
import torch
import torch.nn as nn


ACTIVATION_MAP = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
}


class HeatMLP(nn.Module):
    """
    Feedforward MLP predicting normalized temperature T from normalized (x, y, t).
    Uses Xavier/Glorot uniform initialization and smooth C-infinity activations (nn.Tanh)
    so second spatial derivatives d^2T/dx^2 are well-defined for PINN physics loss.
    """

    def __init__(
        self,
        in_dim: int = 3,
        hidden_layers: int = 3,
        hidden_units: int = 24,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if activation not in ACTIVATION_MAP:
            raise ValueError(f"Unsupported activation: {activation}")

        act_cls = ACTIVATION_MAP[activation]
        layers = []
        prev_dim = in_dim

        for _ in range(hidden_layers):
            linear = nn.Linear(prev_dim, hidden_units)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(act_cls())
            prev_dim = hidden_units

        out_layer = nn.Linear(prev_dim, 1)
        nn.init.xavier_uniform_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.net(coords)


class InverseHeatPINN(HeatMLP):
    """
    Week 3 — Milestone 8: Extends HeatMLP with a trainable thermal diffusivity parameter
    alpha = exp(log_alpha) > 0 discovered directly from noisy sparse sensor measurements.
    """

    def __init__(
        self,
        in_dim: int = 3,
        hidden_layers: int = 3,
        hidden_units: int = 24,
        activation: str = "tanh",
        init_alpha: float = 0.0324,
    ) -> None:
        super().__init__(
            in_dim=in_dim,
            hidden_layers=hidden_layers,
            hidden_units=hidden_units,
            activation=activation,
        )
        self.log_alpha = nn.Parameter(torch.tensor(math.log(max(init_alpha, 1e-6)), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        """Strictly positive thermal diffusivity estimate."""
        return torch.exp(self.log_alpha)

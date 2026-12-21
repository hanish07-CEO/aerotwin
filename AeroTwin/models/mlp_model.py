"""Module 1: Baseline PyTorch MLP for 2D transient turbine blade temperature prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from utils.config import DomainConfig, PhysicsConfig


class ThermalMLP(nn.Module):
    """Fully connected PyTorch MLP mapping (x, y, t) -> Temperature T (K).

    Features:
      - Input normalization from physical domain bounds to [-1, 1]
      - Configurable hidden layers with Tanh activations
      - Xavier uniform weight initialization
      - Smooth affine output scaling to physical temperature units (Kelvin)
    """

    def __init__(
        self,
        hidden_layers: Sequence[int] = (64, 64, 64, 64),
        domain: Optional[DomainConfig] = None,
        physics: Optional[PhysicsConfig] = None,
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.hidden_layers = list(hidden_layers)
        self.domain = domain or DomainConfig()
        self.physics = physics or PhysicsConfig()
        self.activation_name = activation.lower()

        if self.activation_name != "tanh":
            raise ValueError(f"Unsupported activation '{activation}'. Role A requires 'tanh'.")

        # Register normalization buffers so saved state_dict carries domain scaling
        lb = torch.tensor(
            [self.domain.x_min, self.domain.y_min, self.domain.t_min], dtype=torch.float32
        )
        ub = torch.tensor(
            [self.domain.x_max, self.domain.y_max, self.domain.t_max], dtype=torch.float32
        )
        self.register_buffer("lb", lb)
        self.register_buffer("ub", ub)
        self.register_buffer(
            "temp_min", torch.tensor(self.physics.temp_scale_min, dtype=torch.float32)
        )
        self.register_buffer(
            "temp_span",
            torch.tensor(
                max(self.physics.temp_scale_max - self.physics.temp_scale_min, 1.0),
                dtype=torch.float32,
            ),
        )

        layers: List[nn.Module] = []
        in_features = 3
        for width in self.hidden_layers:
            linear = nn.Linear(in_features, width)
            layers.append(linear)
            layers.append(nn.Tanh())
            in_features = width
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Apply Xavier uniform initialization to weights and zero initialization to biases."""
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def normalize_inputs(self, coords: torch.Tensor) -> torch.Tensor:
        """Map (x, y, t) coordinates from [lb, ub] into [-1, 1]."""
        span = torch.clamp(self.ub - self.lb, min=1e-8)
        return 2.0 * (coords - self.lb) / span - 1.0

    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict temperature T(x, y, t).

        Supports either forward(x, y, t) with shape (N, 1) tensors or
        forward(coords) with shape (N, 3) tensor.
        """
        if y is not None and t is not None:
            x_col = x.reshape(-1, 1)
            y_col = y.reshape(-1, 1)
            t_col = t.reshape(-1, 1)
            coords = torch.cat([x_col, y_col, t_col], dim=1)
        else:
            coords = x

        normed = self.normalize_inputs(coords)
        raw_out = self.network(normed)
        return self.temp_min + self.temp_span * raw_out

    @torch.no_grad()
    def predict(
        self,
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        device: Optional[torch.device | str] = None,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """Predict temperature array in NumPy for evaluation and Role A export."""
        self.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device

        x_arr = np.asarray(x, dtype=np.float32).reshape(-1, 1)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        t_arr = np.asarray(t, dtype=np.float32).reshape(-1, 1)

        preds = []
        n = len(x_arr)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xt = torch.from_numpy(x_arr[start:end]).to(dev)
            yt = torch.from_numpy(y_arr[start:end]).to(dev)
            tt = torch.from_numpy(t_arr[start:end]).to(dev)
            out = self.forward(xt, yt, tt).cpu().numpy()
            preds.append(out)

        return np.vstack(preds).reshape(-1)


def save_pytorch_model(
    model: nn.Module,
    filepath: Path | str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model weights, architecture hyperparameters, and optional metadata to .pth."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_class": model.__class__.__name__,
        "state_dict": model.state_dict(),
        "hidden_layers": getattr(model, "hidden_layers", [64, 64, 64, 64]),
        "domain": getattr(model, "domain", DomainConfig()).__dict__,
        "physics": getattr(model, "physics", PhysicsConfig()).__dict__,
        "metadata": metadata or {},
    }
    torch.save(payload, target)
    return target


def load_pytorch_model(
    filepath: Path | str,
    model_cls: type[ThermalMLP] = ThermalMLP,
    device: torch.device | str = "cpu",
    **extra_kwargs: Any,
) -> Tuple[ThermalMLP, Dict[str, Any]]:
    """Restore a saved PyTorch thermal model from a .pth checkpoint."""
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    domain = DomainConfig(**checkpoint["domain"])
    physics = PhysicsConfig(**checkpoint["physics"])
    hidden_layers = checkpoint["hidden_layers"]

    model = model_cls(
        hidden_layers=hidden_layers,
        domain=domain,
        physics=physics,
        **extra_kwargs,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint.get("metadata", {})

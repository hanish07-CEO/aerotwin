"""Configuration dataclasses and domain defaults for AeroTwin Role A."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class DomainConfig:
    """Spatial and temporal domain for the 2D turbine blade cross-section proxy."""

    x_min: float = 0.0
    x_max: float = 1.0  # Normalized blade chord length (m)
    y_min: float = 0.0
    y_max: float = 1.0  # Normalized blade span/thickness coordinate (m)
    t_min: float = 0.0
    t_max: float = 1.0  # Dimensionless / normalized thermal window (s)


@dataclass
class PhysicsConfig:
    """Physical parameters for the 2D transient heat conduction PDE."""

    alpha_true: float = 0.05  # True thermal diffusivity (m^2/s in scaled domain)
    alpha_init: float = 0.12  # Initial guess for inverse PINN estimation
    heat_source_q: float = 0.0  # Volumetric heat source term Q (configurable)
    ambient_temp: float = 300.0  # Base boundary temperature (K)
    hot_peak_temp: float = 950.0  # Peak initial hot-gas impingement temperature (K)
    temp_scale_min: float = 300.0  # Reference min temperature for normalization (K)
    temp_scale_max: float = 950.0  # Reference max temperature for normalization (K)


@dataclass
class DataConfig:
    """Synthetic finite-difference solver and sampling configuration."""

    nx: int = 51
    ny: int = 51
    nt: int = 201
    num_sensors: int = 12
    samples_per_sensor: int = 20
    noise_level: float = 0.015  # Relative Gaussian noise (fraction of delta T)
    num_collocation: int = 4000
    num_ic_points: int = 600
    num_bc_points: int = 800
    val_fraction: float = 0.2
    external_sensors_csv: Optional[str] = None
    external_collocation_csv: Optional[str] = None


@dataclass
class ModelConfig:
    """Neural network architecture hyperparameters."""

    input_dim: int = 3  # (x, y, t)
    output_dim: int = 1  # T
    hidden_layers: List[int] = field(default_factory=lambda: [64, 64, 64, 64])
    activation: str = "tanh"


@dataclass
class LossWeights:
    """Loss weighting coefficients for composite PINN training."""

    data: float = 1.0
    physics: float = 1.0
    initial: float = 1.0
    boundary: float = 1.0


@dataclass
class TrainingConfig:
    """Optimization, scheduling, checkpointing, and early stopping configuration."""

    epochs_mlp: int = 1500
    epochs_pinn: int = 3000
    epochs_deepxde: int = 3000
    epochs_inverse: int = 4000
    learning_rate: float = 1e-3
    alpha_learning_rate: float = 5e-3
    use_scheduler: bool = True
    scheduler_step_size: int = 750
    scheduler_gamma: float = 0.5
    early_stopping_patience: int = 600
    early_stopping_min_delta: float = 1e-7
    use_lbfgs_refinement: bool = False
    lbfgs_max_iter: int = 300
    log_interval: int = 100
    seed: int = 42


@dataclass
class AeroTwinConfig:
    """Master configuration object exported to JSON for reproducibility."""

    project_root: str = "."
    domain: DomainConfig = field(default_factory=DomainConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def ensure_output_dirs(self) -> Dict[str, Path]:
        root = Path(self.project_root)
        paths = {
            "data_raw": root / "data" / "raw",
            "data_processed": root / "data" / "processed",
            "outputs_models": root / "outputs" / "models",
            "outputs_metrics": root / "outputs" / "metrics",
            "outputs_predictions": root / "outputs" / "predictions",
            "outputs_figures": root / "outputs" / "figures",
        }
        for path in paths.values():
            path.mkdir(parents=True, exist_ok=True)
        return paths

    def to_dict(self) -> Dict:
        return asdict(self)

    def save_json(self, filepath: Path | str) -> Path:
        target = Path(filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return target

    @classmethod
    def from_json(cls, filepath: Path | str) -> "AeroTwinConfig":
        with Path(filepath).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            project_root=raw.get("project_root", "."),
            domain=DomainConfig(**raw.get("domain", {})),
            physics=PhysicsConfig(**raw.get("physics", {})),
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            loss_weights=LossWeights(**raw.get("loss_weights", {})),
            training=TrainingConfig(**raw.get("training", {})),
        )


def get_default_config(project_root: str = ".") -> AeroTwinConfig:
    """Return a default AeroTwin Role A configuration."""
    return AeroTwinConfig(project_root=project_root)


def get_domain_bounds_tuple(
    domain: DomainConfig,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Return ((x_min, x_max), (y_min, y_max), (t_min, t_max))."""
    return (
        (domain.x_min, domain.x_max),
        (domain.y_min, domain.y_max),
        (domain.t_min, domain.t_max),
    )

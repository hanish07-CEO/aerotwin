"""Training and optimization pipelines for AeroTwin Role A."""

from training.optimize import run_hyperparameter_experiments
from training.train_deepxde import train_deepxde_pinn
from training.train_inverse import run_inverse_noise_and_seed_experiments, train_inverse_pinn
from training.train_mlp import train_baseline_mlp
from training.train_pinn import train_custom_pinn

__all__ = [
    "train_baseline_mlp",
    "train_custom_pinn",
    "train_deepxde_pinn",
    "train_inverse_pinn",
    "run_inverse_noise_and_seed_experiments",
    "run_hyperparameter_experiments",
]

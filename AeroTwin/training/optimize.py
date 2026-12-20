"""Module 5: Hyperparameter, collocation count, and loss-weighting optimization experiments."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from evaluation.metrics import compute_regression_metrics
from training.train_pinn import train_custom_pinn
from utils.config import AeroTwinConfig, LossWeights
from utils.data_loader import generate_collocation_points


def run_hyperparameter_experiments(
    base_config: AeroTwinConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ref_solution: Dict[str, np.ndarray],
    epochs_per_run: int = 1200,
) -> pd.DataFrame:
    """Run controlled PINN experiments varying LR, hidden size, collocation count, loss weights, and L-BFGS."""
    paths = base_config.ensure_output_dirs()

    experiment_specs: List[Dict[str, Any]] = [
        {
            "exp_id": "EXP_01_BASE",
            "lr": 1e-3,
            "hidden_layers": [64, 64, 64, 64],
            "num_collocation": 4000,
            "weights": LossWeights(data=1.0, physics=1.0, initial=1.0, boundary=1.0),
            "use_lbfgs": False,
            "seed": 42,
        },
        {
            "exp_id": "EXP_02_HIGH_PHYS_WEIGHT",
            "lr": 1e-3,
            "hidden_layers": [64, 64, 64, 64],
            "num_collocation": 4000,
            "weights": LossWeights(data=1.0, physics=5.0, initial=2.0, boundary=2.0),
            "use_lbfgs": False,
            "seed": 42,
        },
        {
            "exp_id": "EXP_03_LOW_LR_WIDE",
            "lr": 5e-4,
            "hidden_layers": [96, 96, 96, 96],
            "num_collocation": 4000,
            "weights": LossWeights(data=1.0, physics=1.0, initial=1.0, boundary=1.0),
            "use_lbfgs": False,
            "seed": 42,
        },
        {
            "exp_id": "EXP_04_DENSE_COLLOCATION",
            "lr": 1e-3,
            "hidden_layers": [64, 64, 64, 64],
            "num_collocation": 8000,
            "weights": LossWeights(data=1.0, physics=2.0, initial=1.0, boundary=1.0),
            "use_lbfgs": False,
            "seed": 123,
        },
        {
            "exp_id": "EXP_05_ADAM_PLUS_LBFGS",
            "lr": 1e-3,
            "hidden_layers": [64, 64, 64, 64],
            "num_collocation": 4000,
            "weights": LossWeights(data=1.0, physics=2.0, initial=2.0, boundary=2.0),
            "use_lbfgs": True,
            "seed": 42,
        },
    ]

    rows: List[Dict[str, Any]] = []
    full_sensor_df = pd.concat([train_df, val_df], ignore_index=True)

    for spec in experiment_specs:
        cfg = copy.deepcopy(base_config)
        cfg.training.learning_rate = spec["lr"]
        cfg.training.seed = spec["seed"]
        cfg.training.use_lbfgs_refinement = spec["use_lbfgs"]
        cfg.model.hidden_layers = spec["hidden_layers"]
        cfg.data.num_collocation = spec["num_collocation"]
        cfg.loss_weights = spec["weights"]

        col_df = generate_collocation_points(cfg, sensor_df=full_sensor_df, seed=spec["seed"])
        result = train_custom_pinn(
            config=cfg,
            train_df=train_df,
            val_df=val_df,
            collocation_df=col_df,
            ref_solution=ref_solution,
            loss_weights=spec["weights"],
            epochs=epochs_per_run,
            learning_rate=spec["lr"],
            use_lbfgs=spec["use_lbfgs"],
            save_outputs=False,
            tag=spec["exp_id"].lower(),
        )

        hist_df = result["history_df"]
        pred_df = result["predictions_df"]
        metrics = compute_regression_metrics(
            pred_df["T_true"].to_numpy(),
            pred_df["T_pred"].to_numpy(),
        )

        rows.append(
            {
                "experiment_id": spec["exp_id"],
                "configuration": (
                    f"layers={spec['hidden_layers']}, lr={spec['lr']}, "
                    f"col={spec['num_collocation']}, w=({spec['weights'].data},"
                    f"{spec['weights'].physics},{spec['weights'].initial},{spec['weights'].boundary}), "
                    f"lbfgs={spec['use_lbfgs']}, seed={spec['seed']}"
                ),
                "training_time_sec": result["train_time_sec"],
                "final_data_loss": float(hist_df["data_loss"].iloc[-1]),
                "final_physics_loss": float(hist_df["physics_loss"].iloc[-1]),
                "mae_K": metrics["mae"],
                "rmse_K": metrics["rmse"],
                "relative_l2": metrics["relative_l2"],
                "alpha_estimated": np.nan,
            }
        )

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(paths["outputs_metrics"] / "experiment_comparison.csv", index=False)
    return comparison_df

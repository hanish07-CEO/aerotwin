"""Quantitative evaluation metrics for AeroTwin Role A models."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from physics.boundary_conditions import (
    analytic_initial_temperature_np,
    boundary_temperature_np,
)
from utils.config import AeroTwinConfig


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute MAE, RMSE, and Relative L2 Error over identical evaluation coordinates."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    denom = max(float(np.linalg.norm(yt)), 1e-12)
    rel_l2 = float(np.linalg.norm(yp - yt) / denom)
    max_err = float(np.max(np.abs(yp - yt)))

    return {
        "mae": mae,
        "rmse": rmse,
        "relative_l2": rel_l2,
        "max_error": max_err,
    }


def compute_pde_residual_metrics(residuals: np.ndarray) -> Dict[str, float]:
    """Summarize PDE residual magnitude across space-time evaluation points."""
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    return {
        "pde_residual_mae": float(np.mean(np.abs(res))),
        "pde_residual_rmse": float(np.sqrt(np.mean(res**2))),
        "pde_residual_max": float(np.max(np.abs(res))),
    }


def compute_ic_bc_errors(
    predict_fn,
    config: AeroTwinConfig,
    n_ic: int = 1000,
    n_bc: int = 1200,
) -> Dict[str, float]:
    """Evaluate Initial Condition and Boundary Condition RMSE/MAE on a standardized grid."""
    rng = np.random.default_rng(config.training.seed + 999)
    dom = config.domain
    phys = config.physics

    # Initial condition test grid (t = t_min)
    x_ic = rng.uniform(dom.x_min, dom.x_max, size=n_ic)
    y_ic = rng.uniform(dom.y_min, dom.y_max, size=n_ic)
    t_ic = np.full(n_ic, dom.t_min)
    T_ic_true = analytic_initial_temperature_np(x_ic, y_ic, dom, phys)
    T_ic_pred = predict_fn(x_ic, y_ic, t_ic)
    ic_metrics = compute_regression_metrics(T_ic_true, T_ic_pred)

    # Boundary condition test points across all 4 walls
    per_edge = n_bc // 4
    x_bc = np.concatenate(
        [
            np.full(per_edge, dom.x_min),
            np.full(per_edge, dom.x_max),
            rng.uniform(dom.x_min, dom.x_max, size=per_edge),
            rng.uniform(dom.x_min, dom.x_max, size=n_bc - 3 * per_edge),
        ]
    )
    y_bc = np.concatenate(
        [
            rng.uniform(dom.y_min, dom.y_max, size=per_edge),
            rng.uniform(dom.y_min, dom.y_max, size=per_edge),
            np.full(per_edge, dom.y_min),
            np.full(n_bc - 3 * per_edge, dom.y_max),
        ]
    )
    t_bc = rng.uniform(dom.t_min, dom.t_max, size=n_bc)
    T_bc_true = boundary_temperature_np(x_bc, y_bc, t_bc, dom, phys)
    T_bc_pred = predict_fn(x_bc, y_bc, t_bc)
    bc_metrics = compute_regression_metrics(T_bc_true, T_bc_pred)

    return {
        "ic_mae": ic_metrics["mae"],
        "ic_rmse": ic_metrics["rmse"],
        "bc_mae": bc_metrics["mae"],
        "bc_rmse": bc_metrics["rmse"],
    }


def evaluate_pytorch_model_on_reference(
    model: torch.nn.Module,
    ref_solution: Dict[str, np.ndarray],
    config: AeroTwinConfig,
    train_time_sec: float = 0.0,
    compute_pde: bool = True,
    alpha: Optional[float] = None,
) -> Dict[str, float]:
    """Compute complete metrics suite for a PyTorch MLP/PINN/InversePINN model."""
    xg, yg, tg = np.meshgrid(
        ref_solution["x"], ref_solution["y"], ref_solution["t"], indexing="ij"
    )
    xg = np.transpose(xg, (2, 0, 1)).reshape(-1)
    yg = np.transpose(yg, (2, 0, 1)).reshape(-1)
    tg = np.transpose(tg, (2, 0, 1)).reshape(-1)
    T_true = ref_solution["T"].reshape(-1)

    if compute_pde and hasattr(model, "predict_with_residual"):
        out = model.predict_with_residual(
            xg, yg, tg, alpha=alpha if alpha is not None else config.physics.alpha_true
        )
        T_pred = out["T"]
        pde_metrics = compute_pde_residual_metrics(out["residual"])
    else:
        T_pred = model.predict(xg, yg, tg)
        pde_metrics = {
            "pde_residual_mae": float("nan"),
            "pde_residual_rmse": float("nan"),
            "pde_residual_max": float("nan"),
        }

    reg_metrics = compute_regression_metrics(T_true, T_pred)
    ic_bc = compute_ic_bc_errors(lambda x, y, t: model.predict(x, y, t), config)

    return {
        **reg_metrics,
        **pde_metrics,
        **ic_bc,
        "training_time_sec": float(train_time_sec),
    }

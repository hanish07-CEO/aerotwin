"""Training pipeline for Module 2: Custom Physics-Informed Neural Network (PINN)."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

from models.mlp_model import save_pytorch_model
from models.pinn_model import ThermalPINN
from physics.boundary_conditions import (
    sample_boundary_condition_points,
    sample_initial_condition_points,
)
from physics.physics_loss import PINNLoss
from utils.config import AeroTwinConfig, LossWeights
from utils.reproducibility import get_device, set_seed


def train_custom_pinn(
    config: AeroTwinConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    collocation_df: pd.DataFrame,
    ref_solution: Optional[Dict[str, np.ndarray]] = None,
    loss_weights: Optional[LossWeights] = None,
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    use_lbfgs: Optional[bool] = None,
    save_outputs: bool = True,
    tag: str = "pinn",
) -> Dict[str, Any]:
    """Train custom PyTorch PINN with composite Data, PDE, IC, and BC losses."""
    set_seed(config.training.seed)
    device = get_device()
    paths = config.ensure_output_dirs()

    n_epochs = int(epochs or config.training.epochs_pinn)
    lr = float(learning_rate or config.training.learning_rate)
    weights = loss_weights or config.loss_weights
    temp_span = max(config.physics.temp_scale_max - config.physics.temp_scale_min, 1.0)
    run_lbfgs = config.training.use_lbfgs_refinement if use_lbfgs is None else use_lbfgs

    model = ThermalPINN(
        hidden_layers=config.model.hidden_layers,
        domain=config.domain,
        physics=config.physics,
        activation=config.model.activation,
    ).to(device)

    criterion = PINNLoss(
        weights=weights,
        temp_scale=temp_span,
        heat_source_q=config.physics.heat_source_q,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.training.scheduler_step_size,
            gamma=config.training.scheduler_gamma,
        )
        if config.training.use_scheduler
        else None
    )

    # Training tensors
    x_d = torch.tensor(train_df["x"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    y_d = torch.tensor(train_df["y"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    t_d = torch.tensor(train_df["t"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    T_d = torch.tensor(
        train_df["temperature"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device
    )

    # Validation sensor tensors
    x_v = torch.tensor(val_df["x"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    y_v = torch.tensor(val_df["y"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    t_v = torch.tensor(val_df["t"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    T_v = torch.tensor(
        val_df["temperature"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device
    )

    # Collocation tensors (autograd enabled)
    x_c = torch.tensor(
        collocation_df["x"].to_numpy(dtype=np.float32).reshape(-1, 1),
        device=device,
        requires_grad=True,
    )
    y_c = torch.tensor(
        collocation_df["y"].to_numpy(dtype=np.float32).reshape(-1, 1),
        device=device,
        requires_grad=True,
    )
    t_c = torch.tensor(
        collocation_df["t"].to_numpy(dtype=np.float32).reshape(-1, 1),
        device=device,
        requires_grad=True,
    )

    ic_batch = sample_initial_condition_points(
        config.data.num_ic_points,
        config.domain,
        config.physics,
        seed=config.training.seed,
        device=device,
    )
    bc_batch = sample_boundary_condition_points(
        config.data.num_bc_points,
        config.domain,
        config.physics,
        seed=config.training.seed,
        device=device,
    )

    best_val_total = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history_rows = []
    ckpt_path = paths["outputs_models"] / f"{tag}_best.pth"

    start_time = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        losses = criterion(
            model=model,
            alpha=config.physics.alpha_true,
            data_batch=(x_d, y_d, t_d, T_d),
            collocation_batch=(x_c, y_c, t_c),
            ic_batch=ic_batch,
            bc_batch=bc_batch,
        )
        losses["total"].backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Validation evaluation (sensor data + physics loss)
        model.eval()
        with torch.no_grad():
            val_data_loss = criterion.data_loss(model, x_v, y_v, t_v, T_v)

        val_composite = (
            weights.data * float(val_data_loss.item())
            + weights.physics * float(losses["physics"].item())
            + weights.initial * float(losses["initial"].item())
            + weights.boundary * float(losses["boundary"].item())
        )

        history_rows.append(
            {
                "epoch": epoch,
                "total_loss": float(losses["total"].item()),
                "data_loss": float(losses["data"].item()),
                "physics_loss": float(losses["physics"].item()),
                "initial_loss": float(losses["initial"].item()),
                "boundary_loss": float(losses["boundary"].item()),
                "val_data_loss": float(val_data_loss.item()),
                "val_composite_loss": val_composite,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if val_composite < best_val_total - config.training.early_stopping_min_delta:
            best_val_total = val_composite
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            if save_outputs:
                save_pytorch_model(
                    model,
                    ckpt_path,
                    metadata={"epoch": epoch, "best_val_composite": best_val_total},
                )
        else:
            no_improve += 1

        if epoch == 1 or epoch % config.training.log_interval == 0 or epoch == n_epochs:
            print(
                f"[{tag.upper()}] Epoch {epoch:4d}/{n_epochs} | "
                f"Total: {float(losses['total'].item()):.4e} | "
                f"Data: {float(losses['data'].item()):.4e} | "
                f"PDE: {float(losses['physics'].item()):.4e} | "
                f"IC: {float(losses['initial'].item()):.4e} | "
                f"BC: {float(losses['boundary'].item()):.4e}"
            )

        if no_improve >= config.training.early_stopping_patience:
            print(f"[{tag.upper()}] Early stopping triggered at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # Optional L-BFGS second-order refinement
    if run_lbfgs:
        print(f"[{tag.upper()}] Running L-BFGS refinement (max_iter={config.training.lbfgs_max_iter})...")
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=config.training.lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            out = criterion(
                model=model,
                alpha=config.physics.alpha_true,
                data_batch=(x_d, y_d, t_d, T_d),
                collocation_batch=(x_c, y_c, t_c),
                ic_batch=ic_batch,
                bc_batch=bc_batch,
            )
            out["total"].backward()
            return out["total"]

        lbfgs.step(closure)

    train_time = time.perf_counter() - start_time
    history_df = pd.DataFrame(history_rows)

    pred_df = None
    res_df = None
    if ref_solution is not None:
        xg, yg, tg = np.meshgrid(
            ref_solution["x"], ref_solution["y"], ref_solution["t"], indexing="ij"
        )
        xg = np.transpose(xg, (2, 0, 1)).reshape(-1)
        yg = np.transpose(yg, (2, 0, 1)).reshape(-1)
        tg = np.transpose(tg, (2, 0, 1)).reshape(-1)
        T_true = ref_solution["T"].reshape(-1)
        eval_out = model.predict_with_residual(
            xg, yg, tg, alpha=config.physics.alpha_true, device=device
        )
        pred_df = pd.DataFrame(
            {
                "x": xg,
                "y": yg,
                "t": tg,
                "T_true": T_true,
                "T_pred": eval_out["T"],
                "abs_error": np.abs(eval_out["T"] - T_true),
            }
        )
        res_df = pd.DataFrame(
            {
                "x": xg,
                "y": yg,
                "t": tg,
                "pde_residual": eval_out["residual"],
                "dT_dt": eval_out["dT_dt"],
                "laplacian": eval_out["laplacian"],
            }
        )

    if save_outputs:
        save_pytorch_model(
            model,
            ckpt_path,
            metadata={"train_time_sec": train_time, "best_val_composite": best_val_total},
        )
        history_df.to_csv(paths["outputs_metrics"] / f"{tag}_history.csv", index=False)
        if pred_df is not None:
            pred_df.to_csv(paths["outputs_predictions"] / f"{tag}_predictions.csv", index=False)
        if res_df is not None:
            res_df.to_csv(paths["outputs_predictions"] / f"{tag}_residuals.csv", index=False)

    return {
        "model": model,
        "history_df": history_df,
        "predictions_df": pred_df,
        "residuals_df": res_df,
        "train_time_sec": train_time,
        "best_val_loss": best_val_total,
        "device": str(device),
    }

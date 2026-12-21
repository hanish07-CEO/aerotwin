"""Training pipeline for Module 1: Baseline PyTorch ThermalMLP (sensor data only)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models.mlp_model import ThermalMLP, save_pytorch_model
from utils.config import AeroTwinConfig
from utils.reproducibility import get_device, set_seed


def _df_to_tensors(
    df: pd.DataFrame,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.tensor(df["x"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    y = torch.tensor(df["y"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    t = torch.tensor(df["t"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    T = torch.tensor(df["temperature"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    return x, y, t, T


def train_baseline_mlp(
    config: AeroTwinConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ref_solution: Optional[Dict[str, np.ndarray]] = None,
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Train standard PyTorch MLP strictly on sparse temperature sensor observations."""
    set_seed(config.training.seed)
    device = get_device()
    paths = config.ensure_output_dirs()

    n_epochs = int(epochs or config.training.epochs_mlp)
    lr = float(learning_rate or config.training.learning_rate)
    temp_span = max(config.physics.temp_scale_max - config.physics.temp_scale_min, 1.0)

    model = ThermalMLP(
        hidden_layers=config.model.hidden_layers,
        domain=config.domain,
        physics=config.physics,
        activation=config.model.activation,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    x_tr, y_tr, t_tr, T_tr = _df_to_tensors(train_df, device)
    x_va, y_va, t_va, T_va = _df_to_tensors(val_df, device)

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history_rows = []

    start_time = time.perf_counter()
    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred_tr = model(x_tr, y_tr, t_tr)
        loss_tr = criterion((pred_tr - T_tr) / temp_span, torch.zeros_like(T_tr))
        loss_tr.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_va = model(x_va, y_va, t_va)
            loss_va = criterion((pred_va - T_va) / temp_span, torch.zeros_like(T_va))

        tr_val = float(loss_tr.item())
        va_val = float(loss_va.item())
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": tr_val,
                "val_loss": va_val,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if va_val < best_val_loss:
            best_val_loss = va_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % config.training.log_interval == 0 or epoch == n_epochs:
            print(
                f"[MLP] Epoch {epoch:4d}/{n_epochs} | "
                f"Train Loss: {tr_val:.6e} | Val Loss: {va_val:.6e}"
            )

    train_time = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    history_df = pd.DataFrame(history_rows)

    pred_df = None
    if ref_solution is not None:
        xg, yg, tg = np.meshgrid(
            ref_solution["x"], ref_solution["y"], ref_solution["t"], indexing="ij"
        )
        # Reorder to (nt, nx, ny) flattening convention matching T_field
        xg = np.transpose(xg, (2, 0, 1)).reshape(-1)
        yg = np.transpose(yg, (2, 0, 1)).reshape(-1)
        tg = np.transpose(tg, (2, 0, 1)).reshape(-1)
        T_true = ref_solution["T"].reshape(-1)
        T_pred = model.predict(xg, yg, tg, device=device)
        pred_df = pd.DataFrame(
            {
                "x": xg,
                "y": yg,
                "t": tg,
                "T_true": T_true,
                "T_pred": T_pred,
                "abs_error": np.abs(T_pred - T_true),
            }
        )

    if save_outputs:
        model_path = paths["outputs_models"] / "mlp_baseline.pth"
        save_pytorch_model(
            model,
            model_path,
            metadata={"train_time_sec": train_time, "best_val_loss": best_val_loss},
        )
        history_df.to_csv(paths["outputs_metrics"] / "mlp_history.csv", index=False)
        if pred_df is not None:
            pred_df.to_csv(paths["outputs_predictions"] / "mlp_predictions.csv", index=False)

    return {
        "model": model,
        "history_df": history_df,
        "predictions_df": pred_df,
        "train_time_sec": train_time,
        "best_val_loss": best_val_loss,
        "device": str(device),
    }

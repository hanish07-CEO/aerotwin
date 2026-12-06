"""
AeroTwin — Role A (Week 1 — Milestone 5)
Plain PyTorch MLP training script predicting temperature T from (x, y, t).
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MinMaxScalerStats, ThermalSensorDataset, split_sensors_leakage_safe
from heat_pde import HeatPDEConfig, generate_reference_dataset
from model import HeatMLP


def compute_metrics(y_pred_k: np.ndarray, y_true_k: np.ndarray) -> dict:
    err = y_pred_k - y_true_k
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rel_l2 = float(np.linalg.norm(err) / max(np.linalg.norm(y_true_k), 1e-8))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true_k - np.mean(y_true_k)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))
    return {"mae_K": mae, "rmse_K": rmse, "relative_l2": rel_l2, "r2_score": r2}


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = HeatPDEConfig()
    coord_cols = ['x', 'y', 't']

    df = pd.read_csv(args.sensor_csv) if args.sensor_csv and Path(args.sensor_csv).exists() else generate_reference_dataset(cfg)[0]
    train_df, val_df = split_sensors_leakage_safe(df, train_ratio=0.75, seed=args.seed)

    x_train_raw = train_df[coord_cols].to_numpy(dtype=np.float32)
    y_train_raw = train_df["T_obs"].to_numpy(dtype=np.float32)
    scaler = MinMaxScalerStats(
        x_min=x_train_raw.min(axis=0),
        x_max=x_train_raw.max(axis=0),
        y_min=float(y_train_raw.min()),
        y_max=float(y_train_raw.max()),
    )

    train_ds = ThermalSensorDataset(train_df, coord_cols, scaler, target_col="T_obs")
    val_ds = ThermalSensorDataset(val_df, coord_cols, scaler, target_col="T_true")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    model = HeatMLP(len(coord_cols), args.hidden_layers, args.hidden_units, args.activation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for bx, by, _ in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * bx.size(0)

        train_mse = loss_sum / len(train_ds)
        model.eval()
        with torch.no_grad():
            v_pred_norm = model(val_ds.x.to(device))
            val_mse = float(criterion(v_pred_norm, val_ds.y.to(device)).item())
            metrics = compute_metrics(scaler.inverse_y(v_pred_norm.cpu().numpy()), val_ds.y_kelvin.numpy())

        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse, **metrics})
        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"[Week 1 MLP] Epoch {epoch:04d}/{args.epochs} | Train MSE: {train_mse:.5f} | Val RMSE: {metrics['rmse_K']:.2f} K | R2: {metrics['r2_score']:.4f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "coord_cols": coord_cols, "scaler": scaler.__dict__}, out_dir / "week1_mlp.pt")
    with open(out_dir / "week1_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"history": history}, f, indent=2)
    print(f"Saved Week 1 checkpoint to {out_dir / 'week1_mlp.pt'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="AeroTwin Role A — Week 1 Basic MLP")
    p.add_argument("--sensor-csv", type=str, default="")
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--lr", type=float, default=0.015)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden-layers", type=int, default=3)
    p.add_argument("--hidden-units", type=int, default=24)
    p.add_argument("--activation", type=str, default="tanh")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="artifacts")
    main(p.parse_args())

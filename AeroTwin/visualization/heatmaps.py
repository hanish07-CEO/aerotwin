"""Scientific temperature, prediction error, and PDE residual heatmaps."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _reshape_slice(
    df: pd.DataFrame,
    t_target: float,
    value_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    unique_t = np.sort(df["t"].unique())
    t_actual = float(unique_t[np.argmin(np.abs(unique_t - t_target))])
    sub = df[np.isclose(df["t"], t_actual)].copy()
    pivot = sub.pivot(index="y", columns="x", values=value_col)
    x_vals = pivot.columns.to_numpy(dtype=np.float64)
    y_vals = pivot.index.to_numpy(dtype=np.float64)
    z_vals = pivot.to_numpy(dtype=np.float64)
    return x_vals, y_vals, z_vals, t_actual


def plot_temperature_timesteps(
    pred_df: pd.DataFrame,
    output_path: Path | str,
    timesteps: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
    model_name: str = "Custom PINN",
) -> Path:
    """Plot 1: Predicted temperature heatmap at multiple time steps."""
    fig, axes = plt.subplots(1, len(timesteps), figsize=(4.5 * len(timesteps), 4.0), constrained_layout=True)
    if len(timesteps) == 1:
        axes = [axes]

    vmin = float(min(pred_df["T_true"].min(), pred_df["T_pred"].min()))
    vmax = float(max(pred_df["T_true"].max(), pred_df["T_pred"].max()))

    im = None
    for ax, t_req in zip(axes, timesteps):
        xv, yv, zv, t_act = _reshape_slice(pred_df, t_req, "T_pred")
        im = ax.imshow(
            zv,
            origin="lower",
            extent=[xv.min(), xv.max(), yv.min(), yv.max()],
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )
        ax.set_title(f"{model_name}\nt = {t_act:.2f} s", fontsize=10)
        ax.set_xlabel("Chord x (m)")
        ax.set_ylabel("Span y (m)")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.88)
        cbar.set_label("Temperature T (K)")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_actual_vs_predicted(
    pred_df: pd.DataFrame,
    output_path: Path | str,
    t_target: float = 0.5,
    model_name: str = "Custom PINN",
) -> Path:
    """Plot 2: Side-by-side FD reference vs predicted temperature and parity scatter."""
    xv, yv, z_true, t_act = _reshape_slice(pred_df, t_target, "T_true")
    _, _, z_pred, _ = _reshape_slice(pred_df, t_target, "T_pred")

    vmin = float(min(z_true.min(), z_pred.min()))
    vmax = float(max(z_true.max(), z_pred.max()))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    im0 = axes[0].imshow(
        z_true,
        origin="lower",
        extent=[xv.min(), xv.max(), yv.min(), yv.max()],
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title(f"FD Reference T (t = {t_act:.2f} s)")
    axes[0].set_xlabel("Chord x (m)")
    axes[0].set_ylabel("Span y (m)")
    fig.colorbar(im0, ax=axes[0], label="Temperature (K)")

    im1 = axes[1].imshow(
        z_pred,
        origin="lower",
        extent=[xv.min(), xv.max(), yv.min(), yv.max()],
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )
    axes[1].set_title(f"{model_name} Predicted T (t = {t_act:.2f} s)")
    axes[1].set_xlabel("Chord x (m)")
    axes[1].set_ylabel("Span y (m)")
    fig.colorbar(im1, ax=axes[1], label="Temperature (K)")

    sub = pred_df.sample(n=min(4000, len(pred_df)), random_state=42)
    axes[2].scatter(sub["T_true"], sub["T_pred"], s=8, alpha=0.45, color="#0284c7", label="Eval Points")
    lims = [pred_df["T_true"].min(), pred_df["T_true"].max()]
    axes[2].plot(lims, lims, "k--", linewidth=1.2, label="Ideal y = x")
    axes[2].set_title(f"Actual vs Predicted ({model_name})")
    axes[2].set_xlabel("Reference Temperature (K)")
    axes[2].set_ylabel("Predicted Temperature (K)")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_prediction_error_heatmap(
    pred_df: pd.DataFrame,
    output_path: Path | str,
    timesteps: Sequence[float] = (0.0, 0.5, 1.0),
    model_name: str = "Custom PINN",
) -> Path:
    """Plot 3: Spatial absolute prediction error |T_pred - T_true| heatmap."""
    fig, axes = plt.subplots(1, len(timesteps), figsize=(4.5 * len(timesteps), 4.0), constrained_layout=True)
    if len(timesteps) == 1:
        axes = [axes]

    vmax = float(np.percentile(pred_df["abs_error"], 99.5))
    im = None
    for ax, t_req in zip(axes, timesteps):
        xv, yv, z_err, t_act = _reshape_slice(pred_df, t_req, "abs_error")
        im = ax.imshow(
            z_err,
            origin="lower",
            extent=[xv.min(), xv.max(), yv.min(), yv.max()],
            cmap="magma",
            vmin=0.0,
            vmax=max(vmax, 1e-6),
        )
        ax.set_title(f"{model_name} |Error|\nt = {t_act:.2f} s")
        ax.set_xlabel("Chord x (m)")
        ax.set_ylabel("Span y (m)")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.88)
        cbar.set_label("Absolute Error |T_pred - T_true| (K)")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_pde_residual_heatmap(
    residuals_df: pd.DataFrame,
    output_path: Path | str,
    timesteps: Sequence[float] = (0.1, 0.5, 1.0),
    model_name: str = "Custom PINN",
) -> Path:
    """Plot 4: Spatial PDE residual magnitude |dT/dt - alpha*lap(T) - Q| heatmap."""
    df = residuals_df.copy()
    df["abs_residual"] = np.abs(df["pde_residual"])

    fig, axes = plt.subplots(1, len(timesteps), figsize=(4.5 * len(timesteps), 4.0), constrained_layout=True)
    if len(timesteps) == 1:
        axes = [axes]

    vmax = float(np.percentile(df["abs_residual"], 99.0))
    im = None
    for ax, t_req in zip(axes, timesteps):
        xv, yv, z_res, t_act = _reshape_slice(df, t_req, "abs_residual")
        im = ax.imshow(
            z_res,
            origin="lower",
            extent=[xv.min(), xv.max(), yv.min(), yv.max()],
            cmap="viridis",
            vmin=0.0,
            vmax=max(vmax, 1e-6),
        )
        ax.set_title(f"{model_name} |PDE Residual|\nt = {t_act:.2f} s")
        ax.set_xlabel("Chord x (m)")
        ax.set_ylabel("Span y (m)")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, shrink=0.88)
        cbar.set_label("|PDE Residual| (K/s)")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target

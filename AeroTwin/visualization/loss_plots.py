"""Training loss curves, data-vs-physics curves, and alpha convergence plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_training_loss_curves(
    histories: Dict[str, pd.DataFrame],
    output_path: Path | str,
) -> Path:
    """Plot 5: Training loss curves across MLP, Custom PINN, and DeepXDE."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)

    for label, df in histories.items():
        if df is None or df.empty:
            continue
        x_col = "epoch" if "epoch" in df.columns else "step"
        if "total_loss" in df.columns:
            y_col = "total_loss"
        elif "train_total_loss" in df.columns:
            y_col = "train_total_loss"
        else:
            y_col = "train_loss"
        ax.semilogy(df[x_col], df[y_col], linewidth=1.8, label=label)

    ax.set_title("Training Loss Convergence Across Role A Models")
    ax.set_xlabel("Training Epoch / Iteration")
    ax.set_ylabel("Dimensionless Loss (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_data_vs_physics_loss(
    pinn_history_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Plot 6: Breakdown of Data, Physics (PDE), IC, and BC losses during PINN training."""
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    ep = pinn_history_df["epoch"]

    for col, label in [
        ("data_loss", "Data Loss (Sensors)"),
        ("physics_loss", "Physics Loss (PDE Residual)"),
        ("initial_loss", "Initial Condition Loss"),
        ("boundary_loss", "Boundary Condition Loss"),
    ]:
        if col in pinn_history_df.columns:
            ax.semilogy(ep, pinn_history_df[col], linewidth=1.7, label=label)

    ax.set_title("Custom PINN Loss Decomposition (Data vs Physics vs IC/BC)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Normalized MSE Loss (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_alpha_convergence(
    inverse_history_df: pd.DataFrame,
    output_path: Path | str,
    summary_df: Optional[pd.DataFrame] = None,
) -> Path:
    """Plot 7: Inverse PINN thermal diffusivity alpha convergence + optional noise sensitivity."""
    ncols = 2 if summary_df is not None and not summary_df.empty else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.5), constrained_layout=True)
    ax0 = axes[0] if ncols == 2 else axes

    ax0.plot(
        inverse_history_df["epoch"],
        inverse_history_df["alpha_estimated"],
        color="#0284c7",
        linewidth=2.0,
        label="Estimated alpha(epoch)",
    )
    true_alpha = float(inverse_history_df["alpha_true"].iloc[0])
    ax0.axhline(
        true_alpha,
        color="#0f172a",
        linestyle="--",
        linewidth=1.5,
        label=f"True alpha = {true_alpha:.4f} m^2/s",
    )
    ax0.set_title("Inverse PINN Thermal Diffusivity Convergence")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Thermal Diffusivity alpha (m^2/s)")
    ax0.grid(alpha=0.25)
    ax0.legend()

    if ncols == 2 and summary_df is not None:
        ax1 = axes[1]
        ax1.errorbar(
            summary_df["noise_level"] * 100.0,
            summary_df["alpha_mean"],
            yerr=summary_df["alpha_std"],
            fmt="o-",
            capsize=5,
            color="#d97706",
            label="Estimated Mean +/- 1 SD",
        )
        ax1.axhline(true_alpha, color="#0f172a", linestyle="--", label="Ground-Truth alpha")
        ax1.set_title("Alpha Recovery Across Sensor Noise Levels")
        ax1.set_xlabel("Gaussian Sensor Noise (% of ΔT)")
        ax1.set_ylabel("Estimated alpha (m^2/s)")
        ax1.grid(alpha=0.25)
        ax1.legend()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target

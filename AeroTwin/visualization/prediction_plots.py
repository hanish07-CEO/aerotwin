"""Model comparison, sensor placement, and boundary/collocation geometry plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.config import DomainConfig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Plot 8: Quantitative comparison across Standard MLP, Custom PINN, and DeepXDE."""
    df = comparison_df[comparison_df["model"] != "FD_Reference"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)

    models = df["model"].tolist()
    x_pos = np.arange(len(models))

    axes[0].bar(x_pos, df["mae"], color=["#64748b", "#0284c7", "#0d9488", "#d97706"][: len(models)])
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(models, rotation=15, ha="right")
    axes[0].set_ylabel("MAE (K)")
    axes[0].set_title("Mean Absolute Error")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x_pos, df["rmse"], color=["#64748b", "#0284c7", "#0d9488", "#d97706"][: len(models)])
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(models, rotation=15, ha="right")
    axes[1].set_ylabel("RMSE (K)")
    axes[1].set_title("Root Mean Squared Error")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(
        x_pos,
        df["relative_l2"] * 100.0,
        color=["#64748b", "#0284c7", "#0d9488", "#d97706"][: len(models)],
    )
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(models, rotation=15, ha="right")
    axes[2].set_ylabel("Relative L2 Error (%)")
    axes[2].set_title("Relative L2 Error")
    axes[2].grid(axis="y", alpha=0.25)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_sensor_locations(
    sensor_df: pd.DataFrame,
    domain: DomainConfig,
    output_path: Path | str,
) -> Path:
    """Plot 9: Spatial distribution and temporal sampling density of synthetic sensors."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)

    unique_sensors = sensor_df.drop_duplicates(subset=["sensor_id"])
    axes[0].scatter(
        unique_sensors["x"],
        unique_sensors["y"],
        s=90,
        c="#dc2626",
        marker="^",
        edgecolors="black",
        label="Thermocouple Probes",
    )
    for _, row in unique_sensors.iterrows():
        axes[0].annotate(
            row["sensor_id"].replace("SYNTH_", ""),
            (row["x"], row["y"]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
        )
    axes[0].set_xlim(domain.x_min, domain.x_max)
    axes[0].set_ylim(domain.y_min, domain.y_max)
    axes[0].set_title("Synthetic Sensor Probe Locations (Blade 2D Cross-Section)")
    axes[0].set_xlabel("Chord x (m)")
    axes[0].set_ylabel("Span y (m)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    sc = axes[1].scatter(
        sensor_df["t"],
        sensor_df["temperature"],
        c=sensor_df["x"],
        cmap="coolwarm",
        s=22,
        alpha=0.8,
    )
    cbar = fig.colorbar(sc, ax=axes[1])
    cbar.set_label("Sensor Chord Position x (m)")
    axes[1].set_title("Noisy Sensor Temperature Observations Over Time")
    axes[1].set_xlabel("Time t (s)")
    axes[1].set_ylabel("Observed Temperature (K)")
    axes[1].grid(alpha=0.25)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target


def plot_boundary_and_collocation_points(
    collocation_df: pd.DataFrame,
    sensor_df: pd.DataFrame,
    domain: DomainConfig,
    output_path: Path | str,
) -> Path:
    """Plot 10: Boundary walls, interior collocation points, and disjoint sensor points."""
    fig = plt.figure(figsize=(12, 5.0), constrained_layout=True)

    ax1 = fig.add_subplot(1, 2, 1)
    sample_col = collocation_df.sample(n=min(1500, len(collocation_df)), random_state=42)
    ax1.scatter(sample_col["x"], sample_col["y"], s=6, alpha=0.45, color="#0284c7", label="Collocation (PDE)")
    unique_sensors = sensor_df.drop_duplicates(subset=["sensor_id"])
    ax1.scatter(
        unique_sensors["x"],
        unique_sensors["y"],
        s=65,
        color="#dc2626",
        marker="^",
        label="Sensors (Data)",
    )
    # Draw domain boundary rectangle
    bx = [domain.x_min, domain.x_max, domain.x_max, domain.x_min, domain.x_min]
    by = [domain.y_min, domain.y_min, domain.y_max, domain.y_max, domain.y_min]
    ax1.plot(bx, by, color="#0f172a", linewidth=2.0, label="Dirichlet Boundary")
    ax1.set_title("2D Spatial Projection: Boundary, Collocation & Sensors")
    ax1.set_xlabel("Chord x (m)")
    ax1.set_ylabel("Span y (m)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    sub_col = collocation_df.sample(n=min(800, len(collocation_df)), random_state=7)
    ax2.scatter(sub_col["x"], sub_col["y"], sub_col["t"], s=5, alpha=0.35, color="#0284c7", label="Collocation")
    ax2.scatter(sensor_df["x"], sensor_df["y"], sensor_df["t"], s=14, color="#dc2626", label="Sensors")
    ax2.set_title("Space-Time Domain (x, y, t)")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_zlabel("t (s)")
    ax2.legend(fontsize=8)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    return target

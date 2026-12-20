"""Synthetic finite-difference reference solver, dataset generation, and CSV validation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from physics.boundary_conditions import (
    analytic_initial_temperature_np,
    boundary_temperature_np,
)
from utils.config import AeroTwinConfig, DomainConfig, PhysicsConfig


REQUIRED_SENSOR_COLUMNS = ["x", "y", "t", "temperature", "sensor_id", "noise_level"]
REQUIRED_COLLOCATION_COLUMNS = ["x", "y", "t"]


class DataValidationError(ValueError):
    """Raised when uploaded or generated sensor/collocation CSV files fail checks."""


def validate_coordinates_dataframe(
    df: pd.DataFrame,
    domain: DomainConfig,
    required_cols: list[str],
    check_duplicates_subset: Optional[list[str]] = None,
    name: str = "dataset",
) -> pd.DataFrame:
    """Validate required columns, NaN/Inf values, domain bounds, and duplicates."""
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise DataValidationError(
            f"{name} is missing required columns: {missing_cols}. Found: {list(df.columns)}"
        )

    if df.empty:
        raise DataValidationError(f"{name} is empty.")

    numeric_cols = [c for c in required_cols if c != "sensor_id"]
    if df[numeric_cols].isna().any().any():
        bad = df[numeric_cols].isna().sum().to_dict()
        raise DataValidationError(f"{name} contains missing/NaN values: {bad}")

    for col in numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.isfinite(vals.to_numpy()).all():
            raise DataValidationError(f"{name} column '{col}' contains non-finite values.")
        df[col] = vals.astype(float)

    eps = 1e-9
    invalid_x = (df["x"] < domain.x_min - eps) | (df["x"] > domain.x_max + eps)
    invalid_y = (df["y"] < domain.y_min - eps) | (df["y"] > domain.y_max + eps)
    invalid_t = (df["t"] < domain.t_min - eps) | (df["t"] > domain.t_max + eps)

    if invalid_x.any() or invalid_y.any() or invalid_t.any():
        raise DataValidationError(
            f"{name} contains out-of-domain coordinates "
            f"(x in [{domain.x_min}, {domain.x_max}], "
            f"y in [{domain.y_min}, {domain.y_max}], "
            f"t in [{domain.t_min}, {domain.t_max}]). "
            f"Invalid counts -> x:{int(invalid_x.sum())}, y:{int(invalid_y.sum())}, t:{int(invalid_t.sum())}"
        )

    if check_duplicates_subset:
        dup_mask = df.duplicated(subset=check_duplicates_subset, keep="first")
        if dup_mask.any():
            raise DataValidationError(
                f"{name} contains {int(dup_mask.sum())} duplicate coordinate records "
                f"on columns {check_duplicates_subset}."
            )

    return df.reset_index(drop=True)


def solve_heat_equation_fd_2d(
    domain: DomainConfig,
    physics: PhysicsConfig,
    nx: int = 51,
    ny: int = 51,
    nt: int = 201,
) -> Dict[str, np.ndarray]:
    """Solve the 2D transient heat equation via explicit finite differences.

    Governing PDE:
        dT/dt = alpha * (d^2T/dx^2 + d^2T/dy^2) + Q

    Automatically sub-steps time internally if the requested output grid violates
    the 2D explicit FTCS stability criterion:
        alpha * dt * (1/dx^2 + 1/dy^2) <= 0.45
    """
    x = np.linspace(domain.x_min, domain.x_max, nx)
    y = np.linspace(domain.y_min, domain.y_max, ny)
    t_out = np.linspace(domain.t_min, domain.t_max, nt)

    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dt_out = t_out[1] - t_out[0]

    alpha = float(physics.alpha_true)
    q_source = float(physics.heat_source_q)

    # Stability bound: r_x + r_y <= 0.45 (< 0.5 theoretical limit)
    max_stable_dt = 0.45 / max(alpha * (1.0 / dx**2 + 1.0 / dy**2), 1e-12)
    substeps = max(1, int(np.ceil(dt_out / max_stable_dt)))
    dt_sub = dt_out / substeps

    xx, yy = np.meshgrid(x, y, indexing="ij")  # shape (nx, ny)
    T = analytic_initial_temperature_np(xx, yy, domain, physics)

    # Enforce Dirichlet boundaries at t = t_min
    T[0, :] = boundary_temperature_np(x[0], y, domain.t_min, domain, physics)
    T[-1, :] = boundary_temperature_np(x[-1], y, domain.t_min, domain, physics)
    T[:, 0] = boundary_temperature_np(x, y[0], domain.t_min, domain, physics)
    T[:, -1] = boundary_temperature_np(x, y[-1], domain.t_min, domain, physics)

    T_history = np.zeros((nt, nx, ny), dtype=np.float64)
    T_history[0] = T.copy()

    rx = alpha * dt_sub / (dx**2)
    ry = alpha * dt_sub / (dy**2)

    for step_idx in range(1, nt):
        t_curr = t_out[step_idx - 1]
        for s in range(substeps):
            t_next = t_curr + (s + 1) * dt_sub
            T_next = T.copy()
            T_next[1:-1, 1:-1] = (
                T[1:-1, 1:-1]
                + rx * (T[2:, 1:-1] - 2.0 * T[1:-1, 1:-1] + T[:-2, 1:-1])
                + ry * (T[1:-1, 2:] - 2.0 * T[1:-1, 1:-1] + T[1:-1, :-2])
                + dt_sub * q_source
            )
            T_next[0, :] = boundary_temperature_np(x[0], y, t_next, domain, physics)
            T_next[-1, :] = boundary_temperature_np(x[-1], y, t_next, domain, physics)
            T_next[:, 0] = boundary_temperature_np(x, y[0], t_next, domain, physics)
            T_next[:, -1] = boundary_temperature_np(x, y[-1], t_next, domain, physics)
            T = T_next
        T_history[step_idx] = T.copy()

    return {
        "x": x,
        "y": y,
        "t": t_out,
        "T": T_history,
        "substeps": np.array([substeps], dtype=np.int64),
    }


def generate_synthetic_sensor_data(
    ref_solution: Dict[str, np.ndarray],
    config: AeroTwinConfig,
    seed: Optional[int] = None,
    noise_level: Optional[float] = None,
) -> pd.DataFrame:
    """Sample sparse, noisy synthetic sensor observations from the FD reference field.

    Clearly tagged as synthetic reference-derived observations (never claimed as real turbine telemetry).
    """
    rng = np.random.default_rng(config.training.seed if seed is None else seed)
    x_grid = ref_solution["x"]
    y_grid = ref_solution["y"]
    t_grid = ref_solution["t"]
    T_field = ref_solution["T"]

    nx, ny, nt = len(x_grid), len(y_grid), len(t_grid)
    num_sensors = config.data.num_sensors
    samples_per_sensor = config.data.samples_per_sensor
    noise_frac = config.data.noise_level if noise_level is None else float(noise_level)

    # Interior spatial locations for embedded thermocouples (away from exact boundaries)
    margin_x = max(2, nx // 10)
    margin_y = max(2, ny // 10)
    candidate_ix = np.arange(margin_x, nx - margin_x)
    candidate_iy = np.arange(margin_y, ny - margin_y)
    grid_pairs = np.array(np.meshgrid(candidate_ix, candidate_iy)).T.reshape(-1, 2)

    chosen_pair_indices = rng.choice(
        len(grid_pairs), size=min(num_sensors, len(grid_pairs)), replace=False
    )
    sensor_pairs = grid_pairs[chosen_pair_indices]

    temp_span = max(config.physics.temp_scale_max - config.physics.temp_scale_min, 1.0)
    noise_std = noise_frac * temp_span

    rows = []
    for s_idx, (ix, iy) in enumerate(sensor_pairs):
        t_indices = np.sort(
            rng.choice(np.arange(1, nt), size=min(samples_per_sensor, nt - 1), replace=False)
        )
        for it in t_indices:
            true_temp = float(T_field[it, ix, iy])
            noisy_temp = true_temp + float(rng.normal(0.0, noise_std))
            rows.append(
                {
                    "x": float(x_grid[ix]),
                    "y": float(y_grid[iy]),
                    "t": float(t_grid[it]),
                    "temperature": noisy_temp,
                    "temperature_clean": true_temp,
                    "sensor_id": f"SYNTH_TC_{s_idx + 1:02d}",
                    "noise_level": noise_frac,
                    "data_source": "synthetic_finite_difference",
                }
            )

    df = pd.DataFrame(rows)
    return validate_coordinates_dataframe(
        df,
        config.domain,
        REQUIRED_SENSOR_COLUMNS,
        check_duplicates_subset=["x", "y", "t"],
        name="synthetic_sensors",
    )


def generate_collocation_points(
    config: AeroTwinConfig,
    sensor_df: Optional[pd.DataFrame] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate interior PDE collocation points disjoint from observed sensor coordinates."""
    rng = np.random.default_rng((config.training.seed if seed is None else seed) + 101)
    dom = config.domain
    target_n = config.data.num_collocation

    sensor_coords = (
        sensor_df[["x", "y", "t"]].to_numpy(dtype=np.float64)
        if sensor_df is not None and not sensor_df.empty
        else np.empty((0, 3), dtype=np.float64)
    )

    eps = 1e-4
    collected = []
    collected_count = 0
    while collected_count < target_n:
        batch_n = int((target_n - collected_count) * 1.25) + 64
        xs = rng.uniform(dom.x_min + eps, dom.x_max - eps, size=batch_n)
        ys = rng.uniform(dom.y_min + eps, dom.y_max - eps, size=batch_n)
        ts = rng.uniform(dom.t_min + eps, dom.t_max, size=batch_n)
        pts = np.column_stack([xs, ys, ts])

        if len(sensor_coords) > 0:
            # Ensure minimum Euclidean separation from any observed sensor point
            dists = np.linalg.norm(pts[:, None, :] - sensor_coords[None, :, :], axis=2)
            keep = dists.min(axis=1) > 1e-3
            pts = pts[keep]

        if len(pts) > 0:
            collected.append(pts)
            collected_count += len(pts)

    all_pts = np.vstack(collected)[:target_n]
    col_df = pd.DataFrame(all_pts, columns=["x", "y", "t"])
    return validate_coordinates_dataframe(
        col_df,
        dom,
        REQUIRED_COLLOCATION_COLUMNS,
        check_duplicates_subset=["x", "y", "t"],
        name="collocation_points",
    )


def load_sensor_csv(filepath: Path | str, domain: DomainConfig) -> pd.DataFrame:
    """Load and validate an external or pre-generated sensor CSV file."""
    df = pd.read_csv(filepath)
    return validate_coordinates_dataframe(
        df,
        domain,
        REQUIRED_SENSOR_COLUMNS,
        check_duplicates_subset=["x", "y", "t"],
        name=str(filepath),
    )


def load_collocation_csv(filepath: Path | str, domain: DomainConfig) -> pd.DataFrame:
    """Load and validate an external or pre-generated collocation points CSV file."""
    df = pd.read_csv(filepath)
    return validate_coordinates_dataframe(
        df,
        domain,
        REQUIRED_COLLOCATION_COLUMNS,
        check_duplicates_subset=["x", "y", "t"],
        name=str(filepath),
    )


def save_reference_solution(ref_solution: Dict[str, np.ndarray], filepath: Path | str) -> Path:
    """Persist numerical FD reference solution separately from PINN training datasets."""
    target = Path(filepath)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **ref_solution)
    return target


def load_reference_solution(filepath: Path | str) -> Dict[str, np.ndarray]:
    """Load saved numerical finite-difference reference solution."""
    data = np.load(filepath)
    return {key: data[key] for key in data.files}


def prepare_and_save_datasets(config: AeroTwinConfig) -> Dict[str, Path | pd.DataFrame | Dict[str, np.ndarray]]:
    """Run FD solver (or load external CSVs), generate datasets, and save to data/."""
    paths = config.ensure_output_dirs()
    root = Path(config.project_root)

    ref_solution = solve_heat_equation_fd_2d(
        domain=config.domain,
        physics=config.physics,
        nx=config.data.nx,
        ny=config.data.ny,
        nt=config.data.nt,
    )
    ref_path = save_reference_solution(ref_solution, paths["data_raw"] / "fd_reference_solution.npz")

    if config.data.external_sensors_csv:
        sensor_df = load_sensor_csv(config.data.external_sensors_csv, config.domain)
    else:
        sensor_df = generate_synthetic_sensor_data(ref_solution, config)

    sensors_path = root / "data" / "sensors.csv"
    sensor_df.to_csv(sensors_path, index=False)

    if config.data.external_collocation_csv:
        collocation_df = load_collocation_csv(config.data.external_collocation_csv, config.domain)
    else:
        collocation_df = generate_collocation_points(config, sensor_df=sensor_df)

    collocation_path = root / "data" / "collocation_points.csv"
    collocation_df.to_csv(collocation_path, index=False)

    # Save deterministic train/validation split of sensor data under data/processed/
    rng = np.random.default_rng(config.training.seed)
    perm = rng.permutation(len(sensor_df))
    n_val = max(1, int(round(len(sensor_df) * config.data.val_fraction)))
    val_df = sensor_df.iloc[perm[:n_val]].reset_index(drop=True)
    train_df = sensor_df.iloc[perm[n_val:]].reset_index(drop=True)
    train_df.to_csv(paths["data_processed"] / "sensors_train.csv", index=False)
    val_df.to_csv(paths["data_processed"] / "sensors_val.csv", index=False)

    return {
        "reference_path": ref_path,
        "sensors_path": sensors_path,
        "collocation_path": collocation_path,
        "reference": ref_solution,
        "sensors_df": sensor_df,
        "collocation_df": collocation_df,
        "train_df": train_df,
        "val_df": val_df,
    }

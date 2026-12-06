"""
AeroTwin — Role A (Physics Core)
Week 1 & Week 2: Leakage-Safe Sensor Dataset + Interior/BC/IC Collocation Point Sampler.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from heat_pde import HeatPDEConfig, boundary_temp_array


@dataclass
class MinMaxScalerStats:
    x_min: np.ndarray
    x_max: np.ndarray
    y_min: float
    y_max: float

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        span = np.maximum(self.x_max - self.x_min, 1e-8)
        return 2.0 * (x - self.x_min) / span - 1.0

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        span = max(self.y_max - self.y_min, 1e-8)
        return 2.0 * (y - self.y_min) / span - 1.0

    def inverse_y(self, y_norm: np.ndarray) -> np.ndarray:
        span = max(self.y_max - self.y_min, 1e-8)
        return self.y_min + 0.5 * (y_norm + 1.0) * span


def split_sensors_leakage_safe(
    df: pd.DataFrame,
    train_ratio: float = 0.75,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Group train/val split strictly by sensor_id to prevent spatiotemporal leakage."""
    sensor_ids = np.array(sorted(df["sensor_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(sensor_ids)

    n_train = max(1, int(round(len(sensor_ids) * train_ratio)))
    train_ids = set(sensor_ids[:n_train])
    train_df = df[df["sensor_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[~df["sensor_id"].isin(train_ids)].reset_index(drop=True)
    return train_df, val_df


class ThermalSensorDataset(Dataset):
    """PyTorch Dataset returning normalized coordinate tensors and temperature targets."""

    def __init__(
        self,
        df: pd.DataFrame,
        coord_cols: List[str],
        scaler: MinMaxScalerStats,
        target_col: str = "T_obs",
    ) -> None:
        coords = df[coord_cols].to_numpy(dtype=np.float32)
        temps = df[target_col].to_numpy(dtype=np.float32).reshape(-1, 1)

        self.x = torch.from_numpy(scaler.transform_x(coords).astype(np.float32))
        self.y = torch.from_numpy(scaler.transform_y(temps).astype(np.float32))
        self.y_kelvin = torch.from_numpy(df["T_true"].to_numpy(dtype=np.float32).reshape(-1, 1))

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx], self.y_kelvin[idx]


def sample_collocation_points(
    cfg: HeatPDEConfig,
    n_interior: int = 2000,
    n_boundary: int = 500,
    n_initial: int = 400,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Week 2 Standalone Collocation Generator (compatible with Role D's collocation NPZ schema).
    Produces interior PDE points, Dirichlet boundary points + targets, and t=0 initial points.
    """
    rng = np.random.default_rng(seed)
    is_3d = cfg.dimension == "3d"

    # Interior collocation points
    ix = rng.uniform(0.0, cfg.length_x, size=(n_interior, 1))
    iy = rng.uniform(0.0, cfg.length_y, size=(n_interior, 1))
    it = rng.uniform(0.0, cfg.duration, size=(n_interior, 1))
    if is_3d:
        iz = rng.uniform(0.0, cfg.length_z, size=(n_interior, 1))
        x_int = np.hstack([ix, iy, iz, it]).astype(np.float32)
    else:
        x_int = np.hstack([ix, iy, it]).astype(np.float32)

    # Boundary points across all 4 lateral faces
    per_edge = max(1, n_boundary // 4)
    bx_list, by_list = [], []
    # x = 0 (leading edge)
    bx_list.append(np.zeros(per_edge))
    by_list.append(rng.uniform(0.0, cfg.length_y, size=per_edge))
    # x = Lx (trailing edge)
    bx_list.append(np.full(per_edge, cfg.length_x))
    by_list.append(rng.uniform(0.0, cfg.length_y, size=per_edge))
    # y = 0 & y = Ly (cooled root / shroud)
    bx_list.append(rng.uniform(0.0, cfg.length_x, size=per_edge))
    by_list.append(np.zeros(per_edge))
    bx_list.append(rng.uniform(0.0, cfg.length_x, size=per_edge))
    by_list.append(np.full(per_edge, cfg.length_y))

    bx = np.concatenate(bx_list)
    by = np.concatenate(by_list)
    bt = rng.uniform(0.0, cfg.duration, size=len(bx))
    b_temp = boundary_temp_array(bx, by, cfg).reshape(-1, 1).astype(np.float32)
    if is_3d:
        bz = rng.uniform(0.0, cfg.length_z, size=len(bx))
        x_bc = np.stack([bx, by, bz, bt], axis=1).astype(np.float32)
    else:
        x_bc = np.stack([bx, by, bt], axis=1).astype(np.float32)

    # Initial condition points (t = 0)
    ic_x = rng.uniform(0.0, cfg.length_x, size=(n_initial, 1))
    ic_y = rng.uniform(0.0, cfg.length_y, size=(n_initial, 1))
    ic_t = np.zeros((n_initial, 1))
    ic_temp = np.full((n_initial, 1), cfg.t_init, dtype=np.float32)
    if is_3d:
        ic_z = rng.uniform(0.0, cfg.length_z, size=(n_initial, 1))
        x_ic = np.hstack([ic_x, ic_y, ic_z, ic_t]).astype(np.float32)
    else:
        x_ic = np.hstack([ic_x, ic_y, ic_t]).astype(np.float32)

    return {
        "x_int": x_int,
        "x_bc": x_bc,
        "y_bc": b_temp,
        "x_ic": x_ic,
        "y_ic": ic_temp,
    }

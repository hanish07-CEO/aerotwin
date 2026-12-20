"""Module 3: Genuine DeepXDE Physics-Informed Neural Network implementation (PyTorch backend)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

# Configure DeepXDE to use PyTorch backend prior to import
os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import pandas as pd
import torch

from physics.boundary_conditions import (
    analytic_initial_temperature_np,
    boundary_temperature_np,
)
from utils.config import AeroTwinConfig, DomainConfig, PhysicsConfig


class DeepXDEThermalPINN:
    """Independent 2D transient heat equation PINN implemented with DeepXDE (PyTorch backend).

    Solves the dimensionless temperature field theta(x, y, t) = (T - T_min) / (T_max - T_min)
    so DeepXDE network outputs remain well-conditioned near [0, 1], then maps predictions
    and PDE residuals back into physical Kelvin units for direct comparison with ThermalPINN.
    """

    def __init__(
        self,
        config: AeroTwinConfig,
        sensor_df: Optional[pd.DataFrame] = None,
        hidden_layers: Optional[Sequence[int]] = None,
    ) -> None:
        self.config = config
        self.domain: DomainConfig = config.domain
        self.physics: PhysicsConfig = config.physics
        self.hidden_layers = list(hidden_layers or config.model.hidden_layers)
        self.sensor_df = sensor_df

        self.temp_min = float(self.physics.temp_scale_min)
        self.temp_span = max(float(self.physics.temp_scale_max - self.physics.temp_scale_min), 1.0)
        self.alpha = float(self.physics.alpha_true)
        self.q_scaled = float(self.physics.heat_source_q) / self.temp_span

        self.geomtime = self._build_geometry()
        self.data = self._build_pde_data()
        self.net = self._build_network()
        self.model = dde.Model(self.data, self.net)

    def _build_geometry(self) -> dde.geometry.GeometryXTime:
        spatial = dde.geometry.Rectangle(
            [self.domain.x_min, self.domain.y_min],
            [self.domain.x_max, self.domain.y_max],
        )
        timedomain = dde.geometry.TimeDomain(self.domain.t_min, self.domain.t_max)
        return dde.geometry.GeometryXTime(spatial, timedomain)

    def _pde_residual(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """DeepXDE PDE residual for normalized temperature theta(x, y, t):
        d(theta)/dt - alpha * (d^2(theta)/dx^2 + d^2(theta)/dy^2) - Q / temp_span = 0
        """
        dtheta_dt = dde.grad.jacobian(y, x, i=0, j=2)
        d2theta_dx2 = dde.grad.hessian(y, x, i=0, j=0)
        d2theta_dy2 = dde.grad.hessian(y, x, i=1, j=1)
        return dtheta_dt - self.alpha * (d2theta_dx2 + d2theta_dy2) - self.q_scaled

    def _ic_value(self, x_np: np.ndarray) -> np.ndarray:
        T_ic = analytic_initial_temperature_np(x_np[:, 0:1], x_np[:, 1:2], self.domain, self.physics)
        return (T_ic - self.temp_min) / self.temp_span

    def _bc_value(self, x_np: np.ndarray) -> np.ndarray:
        T_bc = boundary_temperature_np(
            x_np[:, 0:1], x_np[:, 1:2], x_np[:, 2:3], self.domain, self.physics
        )
        return (T_bc - self.temp_min) / self.temp_span

    def _build_pde_data(self) -> dde.data.TimePDE:
        def on_boundary(x: np.ndarray, on_b: bool) -> bool:
            return on_b

        def on_initial(_: np.ndarray, on_i: bool) -> bool:
            return on_i

        bc = dde.icbc.DirichletBC(self.geomtime, self._bc_value, on_boundary)
        ic = dde.icbc.IC(self.geomtime, self._ic_value, on_initial)

        ic_bcs: list[Any] = [bc, ic]
        if self.sensor_df is not None and not self.sensor_df.empty:
            pts = self.sensor_df[["x", "y", "t"]].to_numpy(dtype=np.float32)
            vals = (
                (self.sensor_df["temperature"].to_numpy(dtype=np.float32).reshape(-1, 1) - self.temp_min)
                / self.temp_span
            )
            ic_bcs.append(dde.icbc.PointSetBC(pts, vals, component=0))

        return dde.data.TimePDE(
            self.geomtime,
            self._pde_residual,
            ic_bcs,
            num_domain=self.config.data.num_collocation,
            num_boundary=self.config.data.num_bc_points,
            num_initial=self.config.data.num_ic_points,
            num_test=1000,
        )

    def _build_network(self) -> dde.nn.FNN:
        layer_sizes = [3] + self.hidden_layers + [1]
        return dde.nn.FNN(layer_sizes, "tanh", "Glorot uniform")

    def compile_and_train(
        self,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        checkpoint_path: Optional[Path | str] = None,
        use_lbfgs: bool = False,
    ) -> Dict[str, Any]:
        """Compile and train the DeepXDE model with Adam (and optional L-BFGS)."""
        iters = int(epochs or self.config.training.epochs_deepxde)
        lr = float(learning_rate or self.config.training.learning_rate)

        weights = [
            self.config.loss_weights.physics,
            self.config.loss_weights.boundary,
            self.config.loss_weights.initial,
        ]
        if self.sensor_df is not None and not self.sensor_df.empty:
            weights.append(self.config.loss_weights.data)

        self.model.compile("adam", lr=lr, loss_weights=weights)

        callbacks = []
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            callbacks.append(
                dde.callbacks.ModelCheckpoint(
                    str(ckpt),
                    save_better_only=True,
                    period=max(100, iters // 10),
                )
            )

        losshistory, train_state = self.model.train(
            iterations=iters,
            display_every=max(100, self.config.training.log_interval),
            callbacks=callbacks,
        )

        if use_lbfgs:
            self.model.compile("L-BFGS", loss_weights=weights)
            losshistory, train_state = self.model.train()

        return {
            "losshistory": losshistory,
            "train_state": train_state,
        }

    def predict(self, x: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Predict physical temperature T (Kelvin) at coordinates (x, y, t)."""
        coords = np.column_stack(
            [
                np.asarray(x, dtype=np.float32).reshape(-1),
                np.asarray(y, dtype=np.float32).reshape(-1),
                np.asarray(t, dtype=np.float32).reshape(-1),
            ]
        )
        theta_pred = self.model.predict(coords).reshape(-1)
        return self.temp_min + self.temp_span * theta_pred

    def predict_pde_residual(self, x: np.ndarray, y: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Evaluate PDE residual in physical Kelvin/s units at coordinates (x, y, t)."""
        coords = np.column_stack(
            [
                np.asarray(x, dtype=np.float32).reshape(-1),
                np.asarray(y, dtype=np.float32).reshape(-1),
                np.asarray(t, dtype=np.float32).reshape(-1),
            ]
        )
        res_norm = self.model.predict(coords, operator=self._pde_residual).reshape(-1)
        return res_norm * self.temp_span

    def save(self, filepath_prefix: Path | str) -> str:
        """Save DeepXDE model weights using DeepXDE's native saver."""
        target = Path(filepath_prefix)
        target.parent.mkdir(parents=True, exist_ok=True)
        return self.model.save(str(target))

"""Training pipeline for Module 3: DeepXDE PINN (PyTorch backend)."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from models.deepxde_model import DeepXDEThermalPINN
from utils.config import AeroTwinConfig
from utils.reproducibility import set_seed


def train_deepxde_pinn(
    config: AeroTwinConfig,
    sensor_df: Optional[pd.DataFrame] = None,
    ref_solution: Optional[Dict[str, np.ndarray]] = None,
    epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Train the independent DeepXDE 2D transient heat PINN and export predictions/residuals."""
    set_seed(config.training.seed)
    paths = config.ensure_output_dirs()

    dde_pinn = DeepXDEThermalPINN(
        config=config,
        sensor_df=sensor_df,
        hidden_layers=config.model.hidden_layers,
    )

    ckpt_prefix = paths["outputs_models"] / "deepxde_pinn"
    start_time = time.perf_counter()
    train_out = dde_pinn.compile_and_train(
        epochs=epochs or config.training.epochs_deepxde,
        learning_rate=learning_rate or config.training.learning_rate,
        checkpoint_path=ckpt_prefix if save_outputs else None,
        use_lbfgs=config.training.use_lbfgs_refinement,
    )
    train_time = time.perf_counter() - start_time

    losshistory = train_out["losshistory"]
    steps = np.asarray(losshistory.steps, dtype=np.int64)
    loss_train = np.asarray(losshistory.loss_train, dtype=np.float64)
    loss_test = np.asarray(losshistory.loss_test, dtype=np.float64)

    hist_dict: Dict[str, Any] = {"step": steps}
    if loss_train.ndim == 2:
        col_names = ["physics_loss", "boundary_loss", "initial_loss", "data_loss"]
        for i in range(loss_train.shape[1]):
            cname = col_names[i] if i < len(col_names) else f"loss_term_{i}"
            hist_dict[f"train_{cname}"] = loss_train[:, i]
        hist_dict["train_total_loss"] = np.sum(loss_train, axis=1)
    if loss_test.ndim == 2 and len(loss_test) == len(steps):
        hist_dict["test_total_loss"] = np.sum(loss_test, axis=1)

    history_df = pd.DataFrame(hist_dict)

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

        T_pred = dde_pinn.predict(xg, yg, tg)
        pde_res = dde_pinn.predict_pde_residual(xg, yg, tg)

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
        res_df = pd.DataFrame(
            {
                "x": xg,
                "y": yg,
                "t": tg,
                "pde_residual": pde_res,
            }
        )

    if save_outputs:
        dde_pinn.save(ckpt_prefix)
        history_df.to_csv(paths["outputs_metrics"] / "deepxde_history.csv", index=False)
        if pred_df is not None:
            pred_df.to_csv(paths["outputs_predictions"] / "deepxde_predictions.csv", index=False)
        if res_df is not None:
            res_df.to_csv(paths["outputs_predictions"] / "deepxde_residuals.csv", index=False)

    return {
        "model": dde_pinn,
        "history_df": history_df,
        "predictions_df": pred_df,
        "residuals_df": res_df,
        "train_time_sec": train_time,
    }

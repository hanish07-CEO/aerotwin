"""Training pipeline for Module 4: Inverse PINN estimation of unknown thermal diffusivity alpha."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from models.inverse_pinn import InverseThermalPINN
from models.mlp_model import save_pytorch_model
from physics.boundary_conditions import (
    sample_boundary_condition_points,
    sample_initial_condition_points,
)
from physics.physics_loss import PINNLoss
from utils.config import AeroTwinConfig
from utils.data_loader import generate_collocation_points, generate_synthetic_sensor_data
from utils.reproducibility import get_device, set_seed


def train_inverse_pinn(
    config: AeroTwinConfig,
    sensor_df: pd.DataFrame,
    collocation_df: pd.DataFrame,
    ref_solution: Optional[Dict[str, np.ndarray]] = None,
    alpha_init: Optional[float] = None,
    epochs: Optional[int] = None,
    seed: Optional[int] = None,
    save_outputs: bool = True,
    tag: str = "inverse_pinn",
) -> Dict[str, Any]:
    """Train InverseThermalPINN to jointly learn T(x, y, t) and unknown alpha > 0."""
    run_seed = config.training.seed if seed is None else int(seed)
    set_seed(run_seed)
    device = get_device()
    paths = config.ensure_output_dirs()

    n_epochs = int(epochs or config.training.epochs_inverse)
    init_alpha = float(config.physics.alpha_init if alpha_init is None else alpha_init)
    true_alpha = float(config.physics.alpha_true)
    temp_span = max(config.physics.temp_scale_max - config.physics.temp_scale_min, 1.0)

    model = InverseThermalPINN(
        alpha_init=init_alpha,
        hidden_layers=config.model.hidden_layers,
        domain=config.domain,
        physics=config.physics,
        activation=config.model.activation,
    ).to(device)

    criterion = PINNLoss(
        weights=config.loss_weights,
        temp_scale=temp_span,
        heat_source_q=config.physics.heat_source_q,
    )

    optimizer = torch.optim.Adam(
        [
            {"params": model.network_parameters(), "lr": config.training.learning_rate},
            {"params": [model.log_alpha], "lr": config.training.alpha_learning_rate},
        ]
    )
    scheduler = (
        torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.training.scheduler_step_size,
            gamma=config.training.scheduler_gamma,
        )
        if config.training.use_scheduler
        else None
    )

    x_d = torch.tensor(sensor_df["x"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    y_d = torch.tensor(sensor_df["y"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    t_d = torch.tensor(sensor_df["t"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device)
    T_d = torch.tensor(
        sensor_df["temperature"].to_numpy(dtype=np.float32).reshape(-1, 1), device=device
    )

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
        config.data.num_ic_points, config.domain, config.physics, seed=run_seed, device=device
    )
    bc_batch = sample_boundary_condition_points(
        config.data.num_bc_points, config.domain, config.physics, seed=run_seed, device=device
    )

    history_rows = []
    start_time = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad()
        losses = criterion(
            model=model,
            alpha=model.alpha,
            data_batch=(x_d, y_d, t_d, T_d),
            collocation_batch=(x_c, y_c, t_c),
            ic_batch=ic_batch,
            bc_batch=bc_batch,
        )
        losses["total"].backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        curr_alpha = model.get_alpha_float()
        abs_err_alpha = abs(curr_alpha - true_alpha)
        rel_err_alpha = abs_err_alpha / max(abs(true_alpha), 1e-12)

        history_rows.append(
            {
                "epoch": epoch,
                "total_loss": float(losses["total"].item()),
                "data_loss": float(losses["data"].item()),
                "physics_loss": float(losses["physics"].item()),
                "initial_loss": float(losses["initial"].item()),
                "boundary_loss": float(losses["boundary"].item()),
                "alpha_estimated": curr_alpha,
                "alpha_true": true_alpha,
                "alpha_abs_error": abs_err_alpha,
                "alpha_rel_error": rel_err_alpha,
            }
        )

        if epoch == 1 or epoch % config.training.log_interval == 0 or epoch == n_epochs:
            print(
                f"[{tag.upper()} seed={run_seed}] Epoch {epoch:4d}/{n_epochs} | "
                f"Total: {float(losses['total'].item()):.4e} | "
                f"alpha={curr_alpha:.6f} (true={true_alpha:.6f}, rel_err={rel_err_alpha*100:.2f}%)"
            )

    train_time = time.perf_counter() - start_time
    final_alpha = model.get_alpha_float()
    abs_err = abs(final_alpha - true_alpha)
    rel_err = abs_err / max(abs(true_alpha), 1e-12)
    history_df = pd.DataFrame(history_rows)

    pred_df = None
    if ref_solution is not None:
        xg, yg, tg = np.meshgrid(
            ref_solution["x"], ref_solution["y"], ref_solution["t"], indexing="ij"
        )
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

    summary = {
        "alpha_true": true_alpha,
        "alpha_init": init_alpha,
        "alpha_estimated": final_alpha,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "train_time_sec": train_time,
        "seed": run_seed,
    }

    if save_outputs:
        save_pytorch_model(
            model,
            paths["outputs_models"] / f"{tag}.pth",
            metadata=summary,
        )
        history_df.to_csv(paths["outputs_metrics"] / f"{tag}_history.csv", index=False)
        if pred_df is not None:
            pred_df.to_csv(paths["outputs_predictions"] / f"{tag}_predictions.csv", index=False)

    return {
        "model": model,
        "history_df": history_df,
        "predictions_df": pred_df,
        "summary": summary,
    }


def run_inverse_noise_and_seed_experiments(
    config: AeroTwinConfig,
    ref_solution: Dict[str, np.ndarray],
    noise_levels: Sequence[float] = (0.0, 0.01, 0.03, 0.05),
    seeds: Sequence[int] = (42, 123, 777),
    epochs: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Repeat inverse PINN training across sensor noise levels and random seeds."""
    paths = config.ensure_output_dirs()
    trial_rows: List[Dict[str, Any]] = []

    for noise in noise_levels:
        for seed in seeds:
            cfg = copy.deepcopy(config)
            cfg.data.noise_level = float(noise)
            cfg.training.seed = int(seed)
            sensor_df = generate_synthetic_sensor_data(
                ref_solution, cfg, seed=seed, noise_level=noise
            )
            col_df = generate_collocation_points(cfg, sensor_df=sensor_df, seed=seed)

            res = train_inverse_pinn(
                config=cfg,
                sensor_df=sensor_df,
                collocation_df=col_df,
                ref_solution=None,
                epochs=epochs or cfg.training.epochs_inverse,
                seed=seed,
                save_outputs=False,
                tag=f"inverse_n{noise:.3f}_s{seed}",
            )
            s = res["summary"]
            s["noise_level"] = float(noise)
            trial_rows.append(s)

    trials_df = pd.DataFrame(trial_rows)
    agg_df = (
        trials_df.groupby("noise_level", as_index=False)
        .agg(
            alpha_true=("alpha_true", "first"),
            alpha_init=("alpha_init", "first"),
            alpha_mean=("alpha_estimated", "mean"),
            alpha_std=("alpha_estimated", "std"),
            abs_error_mean=("abs_error", "mean"),
            abs_error_std=("abs_error", "std"),
            rel_error_mean=("rel_error", "mean"),
            rel_error_std=("rel_error", "std"),
            train_time_mean=("train_time_sec", "mean"),
        )
        .fillna(0.0)
    )

    trials_df.to_csv(paths["outputs_metrics"] / "alpha_estimation_results.csv", index=False)
    agg_df.to_csv(paths["outputs_metrics"] / "alpha_estimation_summary.csv", index=False)

    return {"trials_df": trials_df, "summary_df": agg_df}

"""Fair side-by-side comparison across FD Reference, MLP, Custom PINN, and DeepXDE PINN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from evaluation.metrics import (
    compute_ic_bc_errors,
    compute_pde_residual_metrics,
    compute_regression_metrics,
    evaluate_pytorch_model_on_reference,
)
from utils.config import AeroTwinConfig


def compare_all_models(
    config: AeroTwinConfig,
    ref_solution: Dict[str, np.ndarray],
    mlp_result: Optional[Dict[str, Any]] = None,
    pinn_result: Optional[Dict[str, Any]] = None,
    deepxde_result: Optional[Dict[str, Any]] = None,
    inverse_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate all available Role A models on identical reference coordinates and save JSON/CSV."""
    paths = config.ensure_output_dirs()
    results: Dict[str, Dict[str, Any]] = {}

    # Numerical FD Reference baseline (exact against itself by definition)
    results["FD_Reference"] = {
        "mae": 0.0,
        "rmse": 0.0,
        "relative_l2": 0.0,
        "max_error": 0.0,
        "pde_residual_mae": 0.0,
        "pde_residual_rmse": 0.0,
        "pde_residual_max": 0.0,
        "ic_mae": 0.0,
        "ic_rmse": 0.0,
        "bc_mae": 0.0,
        "bc_rmse": 0.0,
        "training_time_sec": 0.0,
        "note": "Explicit finite-difference numerical reference solution",
    }

    if mlp_result is not None:
        mlp_metrics = evaluate_pytorch_model_on_reference(
            model=mlp_result["model"],
            ref_solution=ref_solution,
            config=config,
            train_time_sec=mlp_result.get("train_time_sec", 0.0),
            compute_pde=False,
        )
        results["Standard_MLP"] = mlp_metrics

    if pinn_result is not None:
        pinn_metrics = evaluate_pytorch_model_on_reference(
            model=pinn_result["model"],
            ref_solution=ref_solution,
            config=config,
            train_time_sec=pinn_result.get("train_time_sec", 0.0),
            compute_pde=True,
            alpha=config.physics.alpha_true,
        )
        results["Custom_PINN"] = pinn_metrics

    if deepxde_result is not None:
        dde_model = deepxde_result["model"]
        xg, yg, tg = np.meshgrid(
            ref_solution["x"], ref_solution["y"], ref_solution["t"], indexing="ij"
        )
        xg = np.transpose(xg, (2, 0, 1)).reshape(-1)
        yg = np.transpose(yg, (2, 0, 1)).reshape(-1)
        tg = np.transpose(tg, (2, 0, 1)).reshape(-1)
        T_true = ref_solution["T"].reshape(-1)

        T_pred = dde_model.predict(xg, yg, tg)
        pde_res = dde_model.predict_pde_residual(xg, yg, tg)
        reg = compute_regression_metrics(T_true, T_pred)
        pde = compute_pde_residual_metrics(pde_res)
        ic_bc = compute_ic_bc_errors(dde_model.predict, config)
        results["DeepXDE_PINN"] = {
            **reg,
            **pde,
            **ic_bc,
            "training_time_sec": float(deepxde_result.get("train_time_sec", 0.0)),
        }

    if inverse_result is not None:
        inv_model = inverse_result["model"]
        inv_metrics = evaluate_pytorch_model_on_reference(
            model=inv_model,
            ref_solution=ref_solution,
            config=config,
            train_time_sec=inverse_result["summary"]["train_time_sec"],
            compute_pde=True,
            alpha=inverse_result["summary"]["alpha_estimated"],
        )
        inv_metrics["alpha_true"] = inverse_result["summary"]["alpha_true"]
        inv_metrics["alpha_estimated"] = inverse_result["summary"]["alpha_estimated"]
        inv_metrics["alpha_rel_error"] = inverse_result["summary"]["rel_error"]
        results["Inverse_PINN"] = inv_metrics

    # Export JSON and CSV comparison table
    json_path = paths["outputs_metrics"] / "evaluation_metrics.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    rows = []
    for name, m in results.items():
        row = {"model": name}
        row.update(m)
        rows.append(row)
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(paths["outputs_metrics"] / "model_comparison.csv", index=False)

    return {"metrics": results, "comparison_df": comp_df, "json_path": json_path}

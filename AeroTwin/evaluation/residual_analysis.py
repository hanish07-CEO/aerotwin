"""Spatial and temporal PDE residual diagnostics for AeroTwin Role A."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def analyze_pde_residuals(
    residuals_df: pd.DataFrame,
    output_csv: Path | str | None = None,
) -> Dict[str, object]:
    """Compute per-timestep and overall PDE residual statistics."""
    if residuals_df is None or residuals_df.empty:
        raise ValueError("residuals_df must be a non-empty DataFrame.")

    df = residuals_df.copy()
    df["abs_residual"] = np.abs(df["pde_residual"])
    df["sq_residual"] = df["pde_residual"] ** 2

    by_time = (
        df.groupby("t", as_index=False)
        .agg(
            residual_mae=("abs_residual", "mean"),
            residual_rmse=("sq_residual", lambda s: float(np.sqrt(np.mean(s)))),
            residual_max=("abs_residual", "max"),
        )
        .sort_values("t")
    )

    overall = {
        "mean_abs_residual": float(df["abs_residual"].mean()),
        "rmse_residual": float(np.sqrt(df["sq_residual"].mean())),
        "max_abs_residual": float(df["abs_residual"].max()),
        "p95_abs_residual": float(np.percentile(df["abs_residual"], 95)),
    }

    if output_csv is not None:
        target = Path(output_csv)
        target.parent.mkdir(parents=True, exist_ok=True)
        by_time.to_csv(target, index=False)

    return {"overall": overall, "by_time": by_time}

"""Evaluation and model comparison modules for AeroTwin Role A."""

from evaluation.compare_models import compare_all_models
from evaluation.metrics import (
    compute_ic_bc_errors,
    compute_pde_residual_metrics,
    compute_regression_metrics,
    evaluate_pytorch_model_on_reference,
)
from evaluation.residual_analysis import analyze_pde_residuals

__all__ = [
    "compare_all_models",
    "compute_ic_bc_errors",
    "compute_pde_residual_metrics",
    "compute_regression_metrics",
    "evaluate_pytorch_model_on_reference",
    "analyze_pde_residuals",
]

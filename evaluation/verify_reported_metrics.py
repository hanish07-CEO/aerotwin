"""Independent check of the metrics Role A reported: recompute them from the saved predictions
and flag any number that doesn't match.

Run: python -m evaluation.verify_reported_metrics
"""
import json
from pathlib import Path

import numpy as np

from evaluation.metrics import max_abs_error, relative_l2, rmse
from evaluation.score_predictions import load_predictions

ROOT = Path("AeroTwin/outputs")
MODEL_FILES = {  # name in evaluation_metrics.json -> predictions CSV
    "Standard_MLP": "mlp_predictions.csv",
    "Custom_PINN": "pinn_predictions.csv",
    "DeepXDE_PINN": "deepxde_predictions.csv",
    "Inverse_PINN": "inverse_pinn_predictions.csv",
}


def recompute(data):
    """The four headline metrics, computed our way."""
    pred, true = data["T_pred"], data["T_true"]
    return {
        "mae": float(np.mean(np.abs(pred - true))),
        "rmse": rmse(pred, true),
        "relative_l2": relative_l2(pred, true),
        "max_error": max_abs_error(pred, true),
    }


def compare(reported, ours, rel_tol=1e-3):
    """List of (metric, reported, ours, ok). ok means they agree within rel_tol (0.1%)."""
    rows = []
    for key, value in ours.items():
        rep = reported.get(key)
        ok = rep is not None and np.isclose(rep, value, rtol=rel_tol, atol=1e-9)
        rows.append((key, rep, value, bool(ok)))
    return rows


def verify(metrics_path=ROOT / "metrics/evaluation_metrics.json", pred_dir=ROOT / "predictions"):
    """{model: compare rows} for every model whose predictions file exists."""
    reported = json.loads(Path(metrics_path).read_text())  # Python's json accepts NaN
    results = {}
    for model, filename in MODEL_FILES.items():
        path = Path(pred_dir) / filename
        if model in reported and path.exists():
            results[model] = compare(reported[model], recompute(load_predictions(path)))
    return results


def format_table(results):
    lines = ["| model | metric | reported | recomputed | match |", "|---|---|---|---|---|"]
    for model, rows in results.items():
        for key, rep, ours, ok in rows:
            rep_s = "missing" if rep is None else f"{rep:.4g}"
            lines.append(f"| {model} | {key} | {rep_s} | {ours:.4g} | {'yes' if ok else 'NO'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    results = verify()
    print(format_table(results))
    bad = sum(not ok for rows in results.values() for *_, ok in rows)
    print(f"\n{bad} mismatches out of {sum(len(r) for r in results.values())} numbers checked")

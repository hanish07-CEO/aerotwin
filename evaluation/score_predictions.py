"""Score a model's saved predictions: a CSV with columns x, y, t, T_true, T_pred.

This is how Role B checks Role A's trained models with the same metrics for every model.
Run: python -m evaluation.score_predictions path/to/pinn_predictions.csv [more.csv ...]
"""
import sys
from pathlib import Path

import numpy as np

from evaluation.metrics import max_abs_error, relative_l2, rmse

REQUIRED = ("t", "T_true", "T_pred")


def load_predictions(path):
    """Read the CSV into a structured array with named columns."""
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))  # 1 row stays an array
    missing = [c for c in REQUIRED if c not in data.dtype.names]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return data


def score(data):
    """Overall metrics, plus the time slice where the model is worst."""
    pred, true, t = data["T_pred"], data["T_true"], data["t"]
    times = np.unique(t)
    per_time = np.array([rmse(pred[t == ti], true[t == ti]) for ti in times])
    worst = int(np.argmax(per_time))
    return {
        "points": int(len(pred)),
        "rmse": rmse(pred, true),
        "max_abs_error": max_abs_error(pred, true),
        "relative_l2": relative_l2(pred, true),
        "worst_time": float(times[worst]),
        "worst_time_rmse": float(per_time[worst]),
    }


def format_table(scores):
    """Markdown table; `scores` maps a model name to the dict from score()."""
    lines = ["| model | points | RMSE | max error | relative L2 | worst t (RMSE there) |",
             "|---|---|---|---|---|---|"]
    for name, s in scores.items():
        lines.append(f"| {name} | {s['points']} | {s['rmse']:.3f} | {s['max_abs_error']:.3f} | "
                     f"{s['relative_l2']:.2e} | {s['worst_time']:g} ({s['worst_time_rmse']:.3f}) |")
    return "\n".join(lines)


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        sys.exit("usage: python -m evaluation.score_predictions file.csv [more.csv ...]")
    print(format_table({Path(p).stem: score(load_predictions(p)) for p in paths}))

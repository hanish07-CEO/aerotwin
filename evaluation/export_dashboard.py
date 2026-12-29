"""Export the PINN results as one small JSON file for the React dashboard.

The full predictions CSV is 33 MB, too big for a browser, so this keeps every 2nd grid point and
every 4th time step. Run: python -m evaluation.export_dashboard
"""
import csv
import json
from pathlib import Path

import numpy as np

from evaluation.score_predictions import load_predictions

OUTPUTS = Path("AeroTwin/outputs")
TARGET = Path("dashboard/src/data/pinn.json")
METRICS = ("mae", "rmse", "relative_l2", "max_error", "training_time_sec")


def to_grid(data):
    """Turn the long table into arrays indexed [time][x][y]. Returns (t, x, y, pred, true)."""
    t, x, y = (np.unique(data[c]) for c in ("t", "x", "y"))
    if len(data) != len(t) * len(x) * len(y):
        raise ValueError("predictions do not cover a full t, x, y grid")
    ordered = data[np.lexsort((data["y"], data["x"], data["t"]))]  # last key sorts first
    shape = (len(t), len(x), len(y))
    return t, x, y, ordered["T_pred"].reshape(shape), ordered["T_true"].reshape(shape)


def build(data, space_step=2, time_step=4):
    """The dictionary the dashboard loads. Temperatures are in kelvin, to 0.1 K."""
    t, x, y, pred, true = to_grid(data)
    keep = (slice(None, None, time_step), slice(None, None, space_step),
            slice(None, None, space_step))
    centre = (slice(None, None, time_step), len(x) // 2, len(y) // 2)
    return {
        "units": {"temperature": "K", "time": "s"},
        "times": t[keep[0]].round(6).tolist(),
        "x": x[keep[1]].round(6).tolist(),
        "y": y[keep[2]].round(6).tolist(),
        "pinn": pred[keep].round(1).tolist(),  # pinn[time][x][y]
        "solver": true[keep].round(1).tolist(),
        "series": [  # rows for the Recharts line chart, at the centre point
            {"time": round(float(a), 6), "pinn": round(float(b), 1), "solver": round(float(c), 1)}
            for a, b, c in zip(t[keep[0]], pred[centre], true[centre])
        ],
    }


def load_metrics(path):
    """One row per model, for the Model Performance section."""
    with open(path, newline="") as f:
        return [{"model": r["model"], **{m: float(r[m]) for m in METRICS}}
                for r in csv.DictReader(f)]


if __name__ == "__main__":
    out = build(load_predictions(OUTPUTS / "predictions/pinn_predictions.csv"))
    out["metrics"] = load_metrics(OUTPUTS / "metrics/model_comparison.csv")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {TARGET} ({TARGET.stat().st_size / 1024:.0f} KB)")

"""Plot how each model's error changes over time, from saved prediction CSVs.

Run: python -m evaluation.plot_error_vs_time AeroTwin/outputs/predictions/*_predictions.csv
Saves docs/model_error_vs_time.png.
"""
import sys
from pathlib import Path

import numpy as np

from evaluation.metrics import rmse
from evaluation.score_predictions import load_predictions


def rmse_by_time(data):
    """(times, rmse at each time), times sorted ascending."""
    t = data["t"]
    times = np.unique(t)
    errs = np.array([rmse(data["T_pred"][t == ti], data["T_true"][t == ti]) for ti in times])
    return times, errs


def plot(curves, out="docs/model_error_vs_time.png"):
    """`curves` maps a model name to (times, errors). Saves the figure and returns its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (times, errs) in curves.items():
        ax.plot(times, errs, label=name, lw=1.5)
    ax.set_yscale("log")  # the MLP is ~10x worse, so a log scale keeps every curve readable
    ax.set_xlabel("time t")
    ax.set_ylabel("RMSE at that time (K)")
    ax.set_title("Model error over time")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        sys.exit("usage: python -m evaluation.plot_error_vs_time file.csv [more.csv ...]")
    curves = {Path(p).stem.replace("_predictions", ""): rmse_by_time(load_predictions(p)) for p in paths}
    for name, (times, errs) in curves.items():
        print(f"{name}: t=0 RMSE {errs[0]:.2f}, final RMSE {errs[-1]:.2f}, median {np.median(errs):.2f}")
    print(f"Saved {plot(curves)}")

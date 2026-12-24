"""Where in the plate is a model wrong? Error map at one time, from a saved predictions CSV.

Run: python -m evaluation.error_map AeroTwin/outputs/predictions/pinn_predictions.csv [t]
Saves docs/error_map_<model>.png (error at t = 0 and at the last time, by default).
"""
import sys
from pathlib import Path

import numpy as np

from evaluation.score_predictions import load_predictions


def error_grid(data, t):
    """Signed error T_pred - T_true on the (y, x) grid at the time nearest to t.

    Returns (xs, ys, err, t_used). err has shape (len(ys), len(xs)).
    """
    times = np.unique(data["t"])
    t_used = float(times[np.argmin(np.abs(times - t))])
    rows = data[data["t"] == t_used]
    xs, ys = np.unique(rows["x"]), np.unique(rows["y"])
    err = np.full((len(ys), len(xs)), np.nan)
    i = np.searchsorted(ys, rows["y"])
    j = np.searchsorted(xs, rows["x"])
    err[i, j] = rows["T_pred"] - rows["T_true"]
    return xs, ys, err, t_used


def worst_point(xs, ys, err):
    """(x, y, error) where the absolute error is largest."""
    i, j = np.unravel_index(np.nanargmax(np.abs(err)), err.shape)
    return float(xs[j]), float(ys[i]), float(err[i, j])


def plot(data, name, times=(0.0, 1.0), out_dir="docs"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grids = [error_grid(data, t) for t in times]
    lim = max(np.nanmax(np.abs(g[2])) for g in grids)  # same colour scale on every panel
    fig, axes = plt.subplots(1, len(times), figsize=(4.2 * len(times), 3.8))
    for ax, (xs, ys, err, t_used) in zip(np.atleast_1d(axes), grids):
        im = ax.pcolormesh(xs, ys, err, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
        ax.set_aspect("equal")
        ax.set_title(f"t = {t_used:g}", fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.colorbar(im, ax=axes, label="T_pred - T_true (K)  red = too hot, blue = too cold")
    fig.suptitle(f"{name}: where the error is")
    out = Path(out_dir) / f"error_map_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m evaluation.error_map file.csv")
    path = sys.argv[1]
    name = Path(path).stem.replace("_predictions", "")
    data = load_predictions(path)
    for t in (0.0, 1.0):
        x, y, e = worst_point(*error_grid(data, t)[:3])
        print(f"{name} t={t:g}: worst error {e:+.2f} K at (x={x:g}, y={y:g})")
    print(f"Saved {plot(data, name)}")

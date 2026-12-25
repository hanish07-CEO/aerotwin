"""Does a small physics residual mean a small error? Compare the PINN's PDE residual with its
real error, time by time.

The residual (how badly the network breaks u_t = alpha * laplacian(u)) is something a PINN can
compute without knowing the answer. If it tracks the real error, we can use it as a warning
light when there is no reference solution.

Run: python -m evaluation.residual_vs_error
Saves docs/residual_vs_error.png.
"""
from pathlib import Path

import numpy as np

from evaluation.plot_error_vs_time import rmse_by_time
from evaluation.score_predictions import load_predictions

PRED = "AeroTwin/outputs/predictions/pinn_predictions.csv"
SUMMARY = "AeroTwin/outputs/predictions/pinn_residual_summary.csv"


def load_residual_summary(path):
    """Columns t, residual_mae, residual_rmse, residual_max (one row per time)."""
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    if "t" not in data.dtype.names or "residual_rmse" not in data.dtype.names:
        raise ValueError(f"{path} needs columns t and residual_rmse")
    return data


def match_times(times_a, values_a, times_b, values_b, tol=1e-9):
    """Keep only the times present in both series. Returns (times, a, b)."""
    keep_a, keep_b = [], []
    for i, t in enumerate(times_a):
        j = np.flatnonzero(np.abs(times_b - t) <= tol)
        if j.size:
            keep_a.append(i)
            keep_b.append(j[0])
    return times_a[keep_a], values_a[keep_a], values_b[keep_b]


def correlation(a, b):
    """Pearson correlation: +1 means they rise and fall together, 0 means unrelated."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        raise ValueError("need at least 2 points with some variation in each series")
    return float(np.corrcoef(a, b)[0, 1])


def plot(times, residual, error, out="docs/residual_vs_error.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(times, error, color="tab:blue", label="real error (RMSE, K)")
    ax1.set_xlabel("time t")
    ax1.set_ylabel("real error RMSE (K)", color="tab:blue")
    ax2 = ax1.twinx()  # second y axis: the two quantities have different units
    ax2.plot(times, residual, color="tab:red", ls="--", label="PDE residual RMSE")
    ax2.set_ylabel("PDE residual RMSE", color="tab:red")
    ax1.set_title(f"PINN: residual vs real error (correlation {correlation(residual, error):.2f})")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    t_err, err = rmse_by_time(load_predictions(PRED))
    summary = load_residual_summary(SUMMARY)
    times, res, err = match_times(summary["t"], summary["residual_rmse"], t_err, err)
    print(f"{len(times)} matching times, correlation {correlation(res, err):.3f}")
    print(f"largest residual at t = {times[np.argmax(res)]:g}, largest error at t = {times[np.argmax(err)]:g}")
    print(f"Saved {plot(times, res, err)}")

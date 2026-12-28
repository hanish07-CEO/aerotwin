"""Which model gives the most accuracy for its training time?

Reads Role A's evaluation_metrics.json (RMSE and training time per model), finds the Pareto
front (models that no other model beats on both speed and accuracy) and plots it.
Run: python -m evaluation.cost_vs_accuracy
Saves docs/cost_vs_accuracy.png.
"""
import json
from pathlib import Path

import numpy as np

METRICS = "AeroTwin/outputs/metrics/evaluation_metrics.json"


def load_models(path=METRICS):
    """{model: (training_time_sec, rmse)} for trained models (the FD reference is skipped)."""
    data = json.loads(Path(path).read_text())
    out = {}
    for name, m in data.items():
        t, e = m.get("training_time_sec"), m.get("rmse")
        if t is None or e is None or not np.isfinite(t) or not np.isfinite(e) or t <= 0:
            continue  # the FD reference has no training time
        out[name] = (float(t), float(e))
    return out


def pareto_front(models):
    """Names of models not dominated: no other model is at least as fast AND at least as
    accurate, and strictly better on one of the two."""
    front = []
    for name, (t, e) in models.items():
        dominated = any(
            t2 <= t and e2 <= e and (t2 < t or e2 < e)
            for other, (t2, e2) in models.items() if other != name
        )
        if not dominated:
            front.append(name)
    return sorted(front, key=lambda n: models[n][0])


def gain_per_minute(models, baseline):
    """RMSE removed per extra training minute, compared with `baseline` (e.g. the MLP)."""
    t0, e0 = models[baseline]
    return {n: (e0 - e) / ((t - t0) / 60) for n, (t, e) in models.items() if n != baseline and t > t0}


def plot(models, out="docs/cost_vs_accuracy.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    front = set(pareto_front(models))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, (t, e) in models.items():
        ax.scatter(t / 60, e, s=50, color="tab:green" if name in front else "tab:gray", zorder=3)
        ax.annotate(name, (t / 60, e), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training time (minutes)")
    ax.set_ylabel("RMSE (K)")
    ax.set_title("Training cost vs accuracy (green = Pareto front)")
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    models = load_models()
    for name, (t, e) in sorted(models.items(), key=lambda kv: kv[1][0]):
        print(f"{name:14s} {t / 60:6.1f} min  RMSE {e:6.2f} K")
    print("Pareto front:", ", ".join(pareto_front(models)))
    if "Standard_MLP" in models:
        for name, g in gain_per_minute(models, "Standard_MLP").items():
            print(f"{name}: {g:.2f} K of RMSE removed per extra training minute vs the MLP")
    print(f"Saved {plot(models)}")

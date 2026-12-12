"""Plot the three kinds of training point. Run: python -m data.plot_collocation
Saves docs/collocation_points.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.collocation import make_training_set

if __name__ == "__main__":
    s = make_training_set(n_collocation=1500, n_boundary=80, n_initial=80)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(s["collocation"][:, 0], s["collocation"][:, 1], s=4, color="tab:blue",
               alpha=0.5, label="collocation (physics enforced)")
    ax.scatter(s["boundary"][:, 0], s["boundary"][:, 1], s=14, color="tab:red",
               label="boundary (T = 0)")
    ax.scatter(s["initial"][:, 0], s["initial"][:, 1], s=14, color="tab:green",
               label="initial (T = sin(pi x))")
    ax.set_xlabel("x (position along rod)")
    ax.set_ylabel("t (time)")
    ax.set_title("Training points in space and time")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8)
    fig.tight_layout()
    out = Path("docs/collocation_points.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

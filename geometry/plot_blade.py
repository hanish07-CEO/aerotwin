"""Plot the blade section with sample points. Run: python -m geometry.plot_blade
Saves docs/blade_geometry.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geometry.blade import airfoil_outline, sample_inside, sample_surface

if __name__ == "__main__":
    outline = airfoil_outline()
    inside = sample_inside(1500)
    surface = sample_surface(80)

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.fill(outline[:, 0], outline[:, 1], color="0.9", zorder=0)
    ax.plot(outline[:, 0], outline[:, 1], color="black", lw=1.2, label="outline")
    ax.scatter(inside[:, 0], inside[:, 1], s=3, color="tab:blue", alpha=0.6,
               label="inside points (physics enforced)")
    ax.scatter(surface[:, 0], surface[:, 1], s=12, color="tab:red", label="surface points (boundary)")
    ax.set_aspect("equal")
    ax.set_xlabel("x along chord")
    ax.set_ylabel("y")
    ax.set_title("Simplified blade section (NACA 0012)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out = Path("docs/blade_geometry.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

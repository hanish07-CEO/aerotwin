"""Plot the blade temperature at three times. Run: python -m solver.plot_blade_heat
Saves docs/blade_heat.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geometry.blade import airfoil_outline
from solver.blade_heat import heat_blade

if __name__ == "__main__":
    times = (0.2, 1.0, 3.0)
    outline = airfoil_outline()
    fig, axes = plt.subplots(len(times), 1, figsize=(8, 6), sharex=True)
    for ax, t_end in zip(axes, times):
        X, Y, mask, u = heat_blade(t_end)
        shown = np.where(mask, u, np.nan)  # blank outside the blade
        im = ax.pcolormesh(X, Y, shown, cmap="inferno", vmin=0.0, vmax=1.0, shading="nearest")
        ax.plot(outline[:, 0], outline[:, 1], color="black", lw=0.8)
        ax.set_aspect("equal")
        ax.set_ylabel("y")
        ax.set_title(f"t = {t_end}  (coldest {u[mask].min():.2f})", fontsize=9)
    axes[-1].set_xlabel("x along chord")
    fig.suptitle("Blade section heating up (surface held at gas temperature 1)")
    fig.colorbar(im, ax=axes, label="temperature (0 = start, 1 = gas)", shrink=0.8)
    out = Path("docs/blade_heat.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

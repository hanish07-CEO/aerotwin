"""Grid convergence study for the blade heat solver: does the answer settle as the grid gets finer?

The finest grid is used as the reference, and each coarser grid is scored against it at a few
probe points on the centre line. Run: python -m evaluation.blade_convergence
"""
import numpy as np

from solver.blade_heat import heat_blade

PROBES_X = (0.1, 0.3, 0.6)  # chord fractions on the centre line y = 0


def probe(X, Y, u, x, y=0.0):
    """Temperature at the grid point nearest to (x, y)."""
    i, j = np.unravel_index(np.argmin((X - x) ** 2 + (Y - y) ** 2), X.shape)
    return float(u[i, j])


def probe_values(nx, t_end=0.5, alpha=1e-3):
    """Centre-line temperatures at PROBES_X on a grid with nx points along the chord."""
    X, Y, _, u = heat_blade(t_end, alpha=alpha, nx=nx)
    return np.array([probe(X, Y, u, x) for x in PROBES_X])


def convergence_study(sizes=(51, 101, 201), reference=401, t_end=0.5, alpha=1e-3):
    """Max probe error of each grid against the reference grid.

    Returns a list of dicts with nx, dx, error and the observed order (None for the first row).
    The order p comes from error ~ dx^p: p = log(e1 / e2) / log(dx1 / dx2).
    """
    ref = probe_values(reference, t_end, alpha)
    rows = []
    for nx in sizes:
        err = float(np.abs(probe_values(nx, t_end, alpha) - ref).max())
        row = {"nx": nx, "dx": 1.0 / (nx - 1), "error": err, "order": None}
        if rows and rows[-1]["error"] > 0 and err > 0:
            row["order"] = float(np.log(rows[-1]["error"] / err) / np.log(rows[-1]["dx"] / row["dx"]))
        rows.append(row)
    return rows


def format_table(rows):
    """Markdown table for docs and the report."""
    lines = ["| nx | dx | max probe error | observed order |", "|---|---|---|---|"]
    for r in rows:
        order = "-" if r["order"] is None else f"{r['order']:.2f}"
        lines.append(f"| {r['nx']} | {r['dx']:.4f} | {r['error']:.2e} | {order} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_table(convergence_study()))

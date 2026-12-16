"""Simplified blade cross-section: a symmetric NACA 4-digit airfoil (NACA 0012 by default).

This is a stand-in for a real turbine blade, built from a published formula so it can be
generated exactly in code. The same outline is built in dashboard/airfoil.js, so the
Python side and the 3D viewer agree on the shape.

Coordinates: x runs along the chord from 0 (leading edge) to `chord` (trailing edge),
y is the height above or below the centre line.
"""
import json
from pathlib import Path

import numpy as np


def _check(chord, t):
    if chord <= 0 or t <= 0:
        raise ValueError(f"chord and thickness ratio must be positive, got chord={chord}, t={t}")


def _check_count(n):
    if int(n) != n or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n}")
    return int(n)


def thickness(x, t=0.12):
    """Half-thickness of the airfoil at chord fraction x (0 to 1), as a fraction of the chord."""
    x = np.asarray(x, dtype=float)
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def airfoil_outline(n=60, chord=1.0, t=0.12):
    """Outline as an array of shape (2n, 2).

    Starts at the trailing edge, runs along the top to the leading edge (index n),
    then back along the bottom. Same points and order as airfoilPoints() in airfoil.js.
    """
    _check(chord, t)
    n = _check_count(n)
    i = np.arange(n + 1)
    xs = (1 - np.cos(np.pi * i / n)) / 2  # cosine spacing: more points at the rounded nose
    top = np.column_stack([xs[::-1] * chord, thickness(xs[::-1], t) * chord])
    bottom = np.column_stack([xs[1:-1] * chord, -thickness(xs[1:-1], t) * chord])
    return np.vstack([top, bottom])


def area(chord=1.0, t=0.12, n=20001):
    """Cross-section area (numerical integration of top plus bottom)."""
    _check(chord, t)
    xs = np.linspace(0.0, 1.0, n)
    return float(2 * np.trapezoid(thickness(xs, t), xs) * chord**2)


def contains(points, chord=1.0, t=0.12, tol=1e-12):
    """True for each (x, y) point inside or on the outline. `points` has shape (n, 2)."""
    _check(chord, t)
    p = np.atleast_2d(np.asarray(points, dtype=float))
    x, y = p[:, 0], p[:, 1]
    in_chord = (x >= 0.0) & (x <= chord)
    half = thickness(np.clip(x / chord, 0.0, 1.0), t) * chord
    return in_chord & (np.abs(y) <= half + tol)


def sample_inside(n, chord=1.0, t=0.12, seed=0):
    """n random points spread evenly over the inside of the blade section.

    Uses rejection sampling: draw points in a box around the blade and keep those inside.
    """
    _check(chord, t)
    n = _check_count(n)
    rng = np.random.default_rng(seed)
    half_max = thickness(np.linspace(0.0, 1.0, 2001), t).max() * chord * 1.01
    kept = np.empty((0, 2))
    while len(kept) < n:
        batch = np.column_stack([
            rng.uniform(0.0, chord, 2 * n),
            rng.uniform(-half_max, half_max, 2 * n),
        ])
        kept = np.vstack([kept, batch[contains(batch, chord, t)]])
    return kept[:n]


def sample_surface(n, chord=1.0, t=0.12, seed=0):
    """n random points on the blade surface, alternating top and bottom.

    Boundary conditions (hot gas outside, cooling inside) are applied here.
    """
    _check(chord, t)
    n = _check_count(n)
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, chord, n)
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return np.column_stack([x, sign * thickness(x / chord, t) * chord])


def write_outline_json(path="geometry/blade_outline.json", n=60, chord=1.0, t=0.12):
    """Save the outline for the 3D viewer."""
    pts = airfoil_outline(n, chord, t)
    data = {
        "name": "NACA 0012 (simplified stand-in for a turbine blade)",
        "chord": chord,
        "thickness_ratio": t,
        "points": [[round(float(x), 6), round(float(y), 6)] for x, y in pts],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


if __name__ == "__main__":
    out = write_outline_json()
    print(f"Saved outline to {out} ({2 * 60} points, area {area():.4f})")

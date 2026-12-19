# Heat on the blade section (2D finite differences)

The blade starts cold (temperature 0) and its surface is suddenly held at the hot-gas
temperature (1). Heat soaks inward by conduction: u_t = alpha * (u_xx + u_yy).

![Blade heating](blade_heat.png)

## Files

| File | Does |
|---|---|
| `solver/heat2d.py` | 2D explicit solver (five-point stencil) on any shape given as a mask |
| `solver/blade_heat.py` | Builds the grid and mask for the NACA 0012 section, runs the heating case |
| `solver/plot_blade_heat.py` | Saves the figure above |

Run `python -m solver.blade_heat` for numbers, `python -m solver.plot_blade_heat` for the figure.

## Method

- Square grid, spacing dx in both directions. A grid point is "inside" if `geometry.blade.contains`
  says so; inside points are updated, outside points are held at the surface temperature.
- Update: `u_new = u + r * (up + down + left + right - 4u)`, with `r = alpha * dt / dx^2`.
- Stable only if `r <= 0.25` (half the 1D limit, because there are two directions).
  `stable_dt` picks 90% of the largest stable step.

## Checks (tests/test_heat2d.py, tests/test_blade_heat.py)

- Unit square with exact solution `exp(-2 alpha pi^2 t) sin(pi x) sin(pi y)`: error below 1e-3,
  and halving dx cuts the error by more than 3x (second order in space).
- No new hot or cold spots appear (maximum principle); a uniform field stays uniform.
- Blade mask is symmetric and its area matches the exact section area within 5%.
- The blade warms up over time, the thick front part (near 30% chord) stays coldest longest,
  and the whole blade reaches the gas temperature eventually.

## Limits

- The curved surface is approximated by grid squares ("staircase"), so points near the
  surface are slightly misplaced. A finer grid reduces this.
- Fixed surface temperature only; no internal cooling channels or convective heat transfer yet.
- This is the reference solution for the 2D PINN: same geometry, same boundary condition.

## Grid convergence (`evaluation/blade_convergence.py`)

Does the answer stop changing as the grid gets finer? Centre-line temperatures at 10%, 30% and
60% of the chord (t = 0.5) are compared with a fine reference grid (nx = 401).
Run `python -m evaluation.blade_convergence`.

| nx | dx | max probe error | observed order |
|---|---|---|---|
| 51 | 0.0200 | 1.52e-01 | - |
| 101 | 0.0100 | 5.12e-02 | 1.57 |
| 201 | 0.0050 | 2.02e-02 | 1.35 |

The order is between 1 and 2, not the full 2 seen on the square. The stencil is second order,
but the staircase surface only places the boundary to within one cell, which is first order.
So on the blade, halving dx cuts the error by about 2.5x, and nx = 201 is accurate to about 0.02.

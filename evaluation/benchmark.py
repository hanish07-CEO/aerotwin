"""Benchmarks: how fast and how accurate is each way of getting the temperature?

Two jobs:
1. `time_call` times any function fairly (warm-up runs, several repeats, median).
   It takes an optional `sync` function so GPU work can be timed correctly later:
   GPU calls return before the work is finished, so pass `torch.cuda.synchronize`
   as `sync` and the clock only stops once the GPU is done.
2. `solver_sweep` and `benchmark_model` produce the numbers for the report:
   solver speed and error at several grid sizes, and the same for any model
   `predict(x, t)`, such as the PINN once it is trained.

Run `python -m evaluation.benchmark` to print the solver table.
"""
import statistics
import time

import numpy as np

from evaluation.compare import compare_to_solver, solver_reference
from evaluation.metrics import max_abs_error
from solver.heat1d import loop_solver, vectorized_solver


def time_call(fn, *args, repeats=5, warmup=1, sync=None, **kwargs):
    """Run `fn(*args, **kwargs)` and return timing stats in seconds.

    `warmup` runs are done first and not counted (they absorb one-off costs such as
    caching or GPU start-up). `sync`, if given, is called after each run, before the
    clock stops. Returns a dict with median, min, max and the run count, plus the
    result of the last run.
    """
    if int(repeats) != repeats or repeats < 1:
        raise ValueError(f"repeats must be a positive integer, got {repeats}")
    if int(warmup) != warmup or warmup < 0:
        raise ValueError(f"warmup must be a non-negative integer, got {warmup}")

    result = None
    for _ in range(int(warmup)):
        result = fn(*args, **kwargs)
        if sync is not None:
            sync()

    times = []
    for _ in range(int(repeats)):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        if sync is not None:
            sync()
        times.append(time.perf_counter() - start)

    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "repeats": int(repeats),
        "result": result,
    }


def _rod_setup(n_points, alpha, t_end):
    """Grid, time step and exact answer for the rod with sin(pi x) start and cold ends."""
    x = np.linspace(0.0, 1.0, n_points)
    dx = x[1] - x[0]
    steps = int(np.ceil(t_end / (0.4 * dx**2 / alpha)))
    dt = t_end / steps
    u0 = np.sin(np.pi * x)
    exact = np.exp(-alpha * np.pi**2 * t_end) * u0
    return u0, dx, dt, steps, exact


def solver_sweep(grid_sizes=(26, 51, 101, 201), alpha=0.01, t_end=1.0,
                 include_loop=True, loop_max_points=101, repeats=3):
    """Time both solvers at several grid sizes and measure their error.

    The plain-loop solver gets slow quickly, so it is only run up to
    `loop_max_points` points. Returns a list of dicts, one per solver and size.
    """
    rows = []
    for n in grid_sizes:
        u0, dx, dt, steps, exact = _rod_setup(n, alpha, t_end)
        solvers = [vectorized_solver]
        if include_loop and n <= loop_max_points:
            solvers.insert(0, loop_solver)
        for solver in solvers:
            stats = time_call(solver, u0, alpha, dx, dt, steps, repeats=repeats)
            rows.append({
                "solver": solver.__name__,
                "n_points": n,
                "steps": steps,
                "median_s": stats["median_s"],
                "max_error": max_abs_error(stats["result"], exact),
            })
    return rows


def benchmark_model(predict, name="model", repeats=5, warmup=1, sync=None, **solver_kwargs):
    """Speed and accuracy of a model on the same space-time grid as `compare_to_solver`.

    `predict(x, t)` follows the same rules as in `evaluation.compare`. Reports the time
    for one call over the whole grid, the time per point, and the accuracy scores.
    """
    x, t, _ = solver_reference(**solver_kwargs)
    stats = time_call(predict, x, t, repeats=repeats, warmup=warmup, sync=sync)
    scores = compare_to_solver(predict, **solver_kwargs)
    return {
        "name": name,
        "n_points": int(x.size),
        "median_s": stats["median_s"],
        "us_per_point": stats["median_s"] / x.size * 1e6,
        **scores,
    }


def format_table(rows, columns):
    """Markdown table of `rows` (list of dicts) with the given columns, for docs and the report."""
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3g}"
        return str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row[c]) for c in columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    rows = solver_sweep()
    print(format_table(rows, ["solver", "n_points", "steps", "median_s", "max_error"]))
    print()

    def exact(x, t, alpha=0.01):
        return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)

    model_rows = [benchmark_model(exact, name="exact formula")]
    print(format_table(model_rows, ["name", "n_points", "median_s", "us_per_point", "rmse"]))

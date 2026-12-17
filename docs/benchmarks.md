# Benchmarks

Goal: compare speed and accuracy fairly, so the report can show what the PINN buys us over
the finite-difference solver.

## Tools (`evaluation/benchmark.py`)

| Function | Does |
|---|---|
| `time_call` | Times any function: warm-up runs first, then several repeats, reports the median |
| `solver_sweep` | Speed and error of both solvers at several grid sizes |
| `benchmark_model` | Speed (total and per point) and accuracy of any `predict(x, t)` |
| `format_table` | Markdown table for docs and the report |

Run `python -m evaluation.benchmark` to print the tables below.

## GPU timing

GPU calls return before the GPU has finished, so a plain timer measures almost nothing.
Pass a sync function so the clock stops only when the work is done:

```python
import torch
row = benchmark_model(pinn_predict, name="PINN (GPU)", sync=torch.cuda.synchronize)
```

The warm-up run (on by default) keeps one-off start-up costs out of the result.

## Solver results (1D rod, alpha = 0.01, t = 1, laptop CPU)

| Solver | Grid points | Time steps | Median time (s) | Max error |
|---|---|---|---|---|
| loop | 26 | 16 | 0.00011 | 1.6e-4 |
| vectorized | 26 | 16 | 0.000026 | 1.6e-4 |
| loop | 51 | 63 | 0.00088 | 4.1e-5 |
| vectorized | 51 | 63 | 0.00010 | 4.1e-5 |
| loop | 101 | 250 | 0.0085 | 1.0e-5 |
| vectorized | 101 | 250 | 0.0007 | 1.0e-5 |
| vectorized | 201 | 1000 | 0.0022 | 2.6e-6 |

Timings vary by machine; the ratios are what matter.

- The NumPy version is about 4 to 12 times faster than plain loops, with the same answer.
- Doubling the grid cuts the error by about 4: the scheme is second-order accurate, as expected.
- The cost grows quickly with grid size, because the stable time step shrinks with dx squared
  (twice the points means four times the steps). This cost is the case for the PINN: once trained,
  it answers any (x, t) directly, with no time stepping.

## Still to do

- Run `benchmark_model` on the trained PINN, on CPU and on GPU, once the model exists.
- Add training time to the comparison: a PINN is only faster when used many times after training.

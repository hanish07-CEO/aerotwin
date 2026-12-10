# Physics audit

Goal for the mid review: show that a trained model obeys the heat equation, including
where it had no training data.

## What `evaluation/physics_audit.py` does

For any function `predict(x, t)` it estimates the residual

    f = dT/dt - alpha * d2T/dx2

at random points over the whole domain (not just at the sensors), using central finite
differences with step 0.01. If the model obeys the equation, `f` is close to 0 everywhere.

| Function | Reports |
|---|---|
| `audit_pde` | RMS, mean and maximum of `abs(f)` over random points |
| `initial_condition_error` | RMS error at t = 0 against sin(pi x) |
| `boundary_error` | largest `abs(T)` at x = 0 and x = 1 |
| `full_audit` | all of the above together |

## Why all three checks are needed

A small residual alone proves little. `T = 0` and `T = 0.5` both satisfy the equation
exactly, yet neither is the right answer. The initial and boundary conditions are what
select the correct solution. The tests include both cases.

## Reference values (1D rod, alpha = 0.01)

| Model | RMS residual | Initial condition RMSE | Boundary max |
|---|---|---|---|
| Exact solution | about 6e-6 | about 0 | about 0 |
| Never cools: sin(pi x) | about 0.07 | 0 | about 0 |
| All zeros | 0 | 0.705 | 0 |
| Exact + 0.5 | about 6e-6 | 0.5 | 0.5 |

## Limits

- 1D only for now. The 3D blade will need `y`, `z` terms and the real boundary conditions.
- Finite differences are an estimate. For a PyTorch model, autograd gives exact derivatives
  and can be used as a second check.

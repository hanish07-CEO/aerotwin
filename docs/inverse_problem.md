# Inverse problem: recovering the diffusivity from sensor data

Forward problem: know alpha, predict temperature.
Inverse problem: know some temperature readings, find the hidden alpha.
(Week 3 of the project plan: "Inverse Discovery".)

## Data

`python -m data.generate_inverse_data` writes two files in `data/raw/` (not committed):

| File | Holds | Who may read it |
|---|---|---|
| `inverse_sensors.csv` | x, t, noisy temperature | the model |
| `inverse_truth.json` | the true alpha (0.015), seed and noise level | evaluation code only |

The forward-problem data used alpha = 0.01. The hidden value is different, so a model
cannot succeed by remembering 0.01. The CSV has no alpha and no clean temperatures.

## Scoring (`evaluation/inverse_check.py`)

`check_estimate(estimated)` returns the absolute error, the percentage error and whether the
estimate is physically possible (alpha must be above zero).

## Classical baseline (`evaluation/inverse_baseline.py`)

`fit_alpha(df)` searches for the alpha whose solver output best matches the readings (least
squares). A PINN that recovers alpha should do about as well. Results with noise of 0.02:

| Noise seed | Recovered alpha | Error |
|---|---|---|
| 42 | 0.01523 | 1.5% |
| 1 | 0.01570 | 4.6% |
| 2 | 0.01517 | 1.1% |
| 3 | 0.01450 | 3.3% |
| none (noise-free) | 0.015000 | 0.002% |

The noise-free result shows the data does contain enough information to identify alpha.
The remaining few percent on noisy data comes from the noise itself, not from the method.

## Limits

- 1D rod only, with fixed ends at 0 and the sine starting shape.
- Alpha is a single constant. The blade will have more unknowns (for example, a
  conductivity that depends on position).

## Is Role A's inverse PINN biased? (`evaluation/alpha_bias.py`)

Run: `python -m evaluation.alpha_bias`. It uses `AeroTwin/outputs/metrics/alpha_estimation_results.csv`
(3 seeds x 4 noise levels, true alpha = 0.05) and builds 95% confidence intervals with the t
distribution, which suits only 3 runs per level.

| noise | runs | mean alpha | 95% CI | bias vs 0.05 | bias real? |
|---|---|---|---|---|---|
| 0 | 3 | 0.04790 | [0.04603, 0.04977] | -4.2% | yes |
| 0.01 | 3 | 0.04790 | [0.04649, 0.04932] | -4.2% | yes |
| 0.03 | 3 | 0.04790 | [0.04684, 0.04896] | -4.2% | yes |
| 0.05 | 3 | 0.04790 | [0.04617, 0.04963] | -4.2% | yes |

All 12 runs: mean 0.04790, 95% CI [0.04756, 0.04824].

- The PINN **underestimates alpha by about 4%**, and 0.05 lies outside every interval. That's a
  systematic bias, not seed luck.
- Sensor noise up to 5% makes **no measurable difference**: the four means agree to 5 decimal
  places. So noise isn't the cause. The likely causes are the training itself: too few epochs for
  alpha to finish moving from its start value of 0.12, or the PDE loss weight.
- Suggestion for Role A: train longer or start alpha closer to the expected range, then check
  whether the bias shrinks.

## Was training stopped too early? (`evaluation/training_audit.py`)

![Training audit](training_audit.png)

Run: `python -m evaluation.training_audit`. It reads Role A's training histories.

- **Both PINNs had converged.** Total loss fell only 4.1% (Custom PINN) and 2.3% (Inverse PINN)
  over the last 10% of epochs.
- **The initial-condition loss is the biggest term left** at the end (about 40% of the remaining
  loss in both PINNs). This matches the error map: the models are worst at t = 0.
- **Alpha had stopped moving.** It overshoots to 0.038 near epoch 400, then creeps back and
  flattens at 0.0485 by epoch 2000. At its final rate it would need about 18,000 more epochs to
  reach 0.05.
- **This rules out "too few epochs"**, the earlier guess above. The likelier cause is the
  poorly fit initial condition: the network can lower the leftover initial-condition error by
  adjusting alpha, which pulls it away from the true value. Suggested fix for Role A: weight the
  initial-condition loss more, or add more initial-condition points, then re-check alpha.

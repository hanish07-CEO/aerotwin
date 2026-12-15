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

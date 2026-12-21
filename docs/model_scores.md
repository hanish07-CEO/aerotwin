# Scoring the trained models (Role A's predictions)

`evaluation/score_predictions.py` reads a predictions CSV (`x, y, t, T_true, T_pred`) and scores it
with the same metrics as every other model (`evaluation/metrics.py`). It also finds the time
slice where the model is worst.

Run: `python -m evaluation.score_predictions AeroTwin/outputs/predictions/*_predictions.csv`

## Results on the Aslina-15 branch (20 Dec)

| model | points | RMSE | max error | relative L2 | worst t (RMSE there) |
|---|---|---|---|---|---|
| inverse_pinn_predictions | 522801 | 4.665 | 59.623 | 1.06e-02 | 0 (12.121) |
| mlp_predictions | 522801 | 61.297 | 283.591 | 1.39e-01 | 0 (94.442) |
| pinn_predictions | 522801 | 4.787 | 60.724 | 1.08e-02 | 0 (12.630) |

Temperatures are in kelvin.

## What it shows

- The PINN is about **13x more accurate** than the plain MLP (RMSE 4.8 K vs 61.3 K) on the same
  points. The physics loss is doing real work.
- The inverse PINN (which also learns alpha) is as accurate as the forward PINN.
- All three models are worst at **t = 0**, the initial condition. The PINN is off by about 24 K at
  the very first points. A next step is to weight the initial-condition loss higher, or to check
  that the initial condition is sampled densely enough.

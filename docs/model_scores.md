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

## Error over time (`evaluation/plot_error_vs_time.py`)

![Model error over time](model_error_vs_time.png)

| model | RMSE at t = 0 | final RMSE | median RMSE |
|---|---|---|---|
| pinn | 12.63 | 3.31 | 3.17 |
| inverse_pinn | 12.12 | 3.71 | 3.29 |
| deepxde | 17.55 | 8.75 | 7.21 |
| mlp | 94.44 | 42.84 | 56.27 |

- Every model is worst at the start. The PINNs drop from about 12 K to about 2 K by t = 0.6,
  then drift back up to about 3.5 K at the end. So the initial condition and the end of the time
  window are where training needs more points or more weight.
- The DeepXDE PINN follows the same shape but sits about 2x higher than our PINN.
- The MLP has no physics loss and stays 10x to 20x worse throughout.

## Where the PINN is wrong (`evaluation/error_map.py`)

![PINN error map](error_map_pinn.png)

Run: `python -m evaluation.error_map AeroTwin/outputs/predictions/pinn_predictions.csv`

- **t = 0:** the worst error is -60.7 K at the left edge (x = 0, y = 0.48). The PINN is too cold
  there, then too hot just inside it. That's where the hot boundary meets the cold initial
  condition, a sudden jump that a smooth network can't follow. Inside the plate, the error is a
  wavy +/-20 K pattern, which means the network hasn't fit the initial condition well.
- **t = 1:** the error is small almost everywhere. The worst is -20.6 K at the corner (x = 1, y = 0).
- Suggestions for Role A: more initial-condition points near x = 0, a higher weight on the
  initial-condition loss, or a smoothed initial condition at the hot edge.

## Does the PDE residual warn us about real error? (`evaluation/residual_vs_error.py`)

![Residual vs error](residual_vs_error.png)

Run: `python -m evaluation.residual_vs_error`

- Over the 201 time steps, the PINN's PDE residual and its real error have a **correlation of 0.94**.
  Both are largest at t = 0.
- So the residual, which the PINN can compute without knowing the answer, is a good warning
  light for the digital twin when no reference solution exists.
- It isn't perfect. Between t = 0.4 and 0.8 the residual stays flat while the error keeps falling,
  so treat the residual as a rough guide over time, not as an exact error bar.

## Independent check of Role A's reported metrics (`evaluation/verify_reported_metrics.py`)

Run: `python -m evaluation.verify_reported_metrics`

We recomputed MAE, RMSE, relative L2 and max error for all four models from the saved predictions,
using our own `evaluation/metrics.py`, and compared them with `AeroTwin/outputs/metrics/evaluation_metrics.json`.

**Result: 16 of 16 numbers match (within 0.1%).** The headline results in the mid review can be
quoted with confidence:

| model | RMSE (K) | relative L2 | max error (K) |
|---|---|---|---|
| Custom PINN | 4.79 | 1.08e-02 | 60.7 |
| Inverse PINN | 4.66 | 1.06e-02 | 59.6 |
| DeepXDE PINN | 8.32 | 1.88e-02 | 78.3 |
| Standard MLP | 61.30 | 1.39e-01 | 283.6 |

## Training cost vs accuracy (`evaluation/cost_vs_accuracy.py`)

![Cost vs accuracy](cost_vs_accuracy.png)

Run: `python -m evaluation.cost_vs_accuracy`. It uses the training times in `evaluation_metrics.json`.

| model | training time | RMSE |
|---|---|---|
| Standard MLP | 0.2 min | 61.30 K |
| Inverse PINN | 21.3 min | 4.66 K |
| Custom PINN | 22.2 min | 4.79 K |
| DeepXDE PINN | 26.2 min | 8.32 K |

- **Pareto front:** the MLP (fastest) and the Inverse PINN (most accurate). The Custom and DeepXDE
  PINNs are each beaten on both speed and accuracy by the Inverse PINN.
- Against the MLP, the PINNs remove about 2 to 2.7 K of error per extra minute of training.
  That's a good trade for a digital twin, which is trained once and then queried many times.
- DeepXDE is both the slowest and the least accurate of the PINNs, so our custom code is the better choice.
- These are single-run training times from Role A's machine, so treat small gaps (21 vs 22 min) as ties.

## Review of Role A's hyperparameter experiments (`evaluation/experiment_review.py`)

Run: `python -m evaluation.experiment_review`. It reads `AeroTwin/outputs/metrics/experiment_comparison.csv`
and compares each experiment with the base run (EXP_01, RMSE 5.78 K).

| experiment | what changed vs base | RMSE change | time change | one change only? |
|---|---|---|---|---|
| EXP_02_HIGH_PHYS_WEIGHT | w: (1,1,1,1) -> (1,5,2,2) | +5% | +10% | yes |
| EXP_03_LOW_LR_WIDE | layers 64 -> 96 wide; lr 0.001 -> 0.0005 | -2% | +39% | NO |
| EXP_04_DENSE_COLLOCATION | col 4000 -> 8000; seed 42 -> 123; w (1,1,1,1) -> (1,2,1,1) | +21% | +56% | NO |
| EXP_05_ADAM_PLUS_LBFGS | lbfgs False -> True; w (1,1,1,1) -> (1,2,2,2) | -39% | -60% | NO |

- **Best run: Adam + L-BFGS** (EXP_05, 3.53 K), which is also the fastest. It's the clear winner and
  should be the default.
- **3 of 4 experiments change more than one setting**, so we can't say which change caused their
  result. For example, EXP_04 changes collocation count, loss weights *and* the seed. Its 21% worse
  result may be just the different seed.
- EXP_02 (higher physics and initial/boundary weights) is a clean test, and it didn't help (+5%).
- Suggested follow-ups for the final report, one change each: L-BFGS alone, 8000 collocation
  points alone, seed 123 alone (to measure seed noise), and a higher initial-condition weight
  alone (to test the alpha bias explanation in `inverse_problem.md`).

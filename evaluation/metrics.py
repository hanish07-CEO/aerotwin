"""Error metrics for comparing a model's predictions with the true values."""
import numpy as np


def _prepare(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs true {true.shape}")
    if pred.size == 0:
        raise ValueError("Inputs must not be empty")
    return pred, true


def rmse(pred, true):
    """Root mean squared error: the typical size of the error, in the units of T."""
    pred, true = _prepare(pred, true)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def max_abs_error(pred, true):
    """Largest single error anywhere."""
    pred, true = _prepare(pred, true)
    return float(np.max(np.abs(pred - true)))


def relative_l2(pred, true):
    """||pred - true|| / ||true||: error as a fraction of the size of the true values.

    0 means a perfect match. Predicting all zeros gives exactly 1.
    """
    pred, true = _prepare(pred, true)
    denom = np.linalg.norm(true)
    if denom == 0:
        raise ValueError("Relative error is undefined when the true values are all zero")
    return float(np.linalg.norm(pred - true) / denom)

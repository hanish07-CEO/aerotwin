"""Score an estimate of the hidden diffusivity against the true value."""
import json
from pathlib import Path


def load_true_alpha(path="data/raw/inverse_truth.json"):
    return float(json.loads(Path(path).read_text())["true_alpha"])


def alpha_error(estimated, true):
    """Absolute error, percentage error and whether the estimate is physically possible.

    Diffusivity cannot be zero or negative, so is_physical is False for such estimates.
    """
    if true <= 0:
        raise ValueError(f"True alpha must be positive, got {true}")
    absolute = abs(estimated - true)
    return {
        "estimated": float(estimated),
        "true": float(true),
        "abs_error": float(absolute),
        "percent_error": float(100.0 * absolute / true),
        "is_physical": bool(estimated > 0),
    }


def check_estimate(estimated, path="data/raw/inverse_truth.json"):
    """Compare an estimate with the true alpha stored in the truth file."""
    return alpha_error(estimated, load_true_alpha(path))

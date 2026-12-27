"""Is the inverse PINN's estimate of alpha biased, and does sensor noise make it worse?

Uses Role A's per-run results (one row per seed and noise level). For each noise level we take
the mean estimate and a 95% confidence interval. If the interval does not contain the true alpha,
the error is a systematic bias, not bad luck with the random seed.

Run: python -m evaluation.alpha_bias
"""
import numpy as np
from scipy import stats

RESULTS = "AeroTwin/outputs/metrics/alpha_estimation_results.csv"


def load_results(path=RESULTS):
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    for col in ("alpha_true", "alpha_estimated", "noise_level"):
        if col not in data.dtype.names:
            raise ValueError(f"{path} is missing column {col}")
    return data


def confidence_interval(values, level=0.95):
    """(mean, low, high) using the t distribution, which suits small samples like 3 seeds."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        raise ValueError("need at least 2 runs for a confidence interval")
    mean = values.mean()
    half = stats.t.ppf((1 + level) / 2, df=len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(mean), float(mean - half), float(mean + half)


def bias_by_noise(data):
    """One dict per noise level: runs, mean, CI, relative bias, and whether the bias is real."""
    rows = []
    for noise in np.unique(data["noise_level"]):
        sel = data[data["noise_level"] == noise]
        true = float(sel["alpha_true"][0])
        mean, low, high = confidence_interval(sel["alpha_estimated"])
        rows.append({
            "noise": float(noise), "runs": len(sel), "mean": mean, "low": low, "high": high,
            "rel_bias": (mean - true) / true, "significant": not (low <= true <= high),
        })
    return rows


def noise_trend(rows):
    """Slope of relative bias against noise level. Near 0 means noise isn't driving the error."""
    noise = np.array([r["noise"] for r in rows])
    bias = np.array([r["rel_bias"] for r in rows])
    return float(np.polyfit(noise, bias, 1)[0])


def format_table(rows, alpha_true):
    lines = [f"| noise | runs | mean alpha | 95% CI | bias vs {alpha_true:g} | bias real? |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['noise']:g} | {r['runs']} | {r['mean']:.5f} | [{r['low']:.5f}, {r['high']:.5f}] | "
                     f"{100 * r['rel_bias']:+.1f}% | {'yes' if r['significant'] else 'no'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    data = load_results()
    rows = bias_by_noise(data)
    print(format_table(rows, float(data["alpha_true"][0])))
    all_mean, all_low, all_high = confidence_interval(data["alpha_estimated"])
    print(f"\nAll {len(data)} runs: mean {all_mean:.5f}, 95% CI [{all_low:.5f}, {all_high:.5f}]")
    print(f"Bias change per unit noise: {noise_trend(rows):+.3f}")

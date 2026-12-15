"""Mock sensor data for the inverse problem: recover a hidden diffusivity from readings.

Run from the project root:  python -m data.generate_inverse_data
Writes two files in data/raw/:
  inverse_sensors.csv   columns x, t, temperature (noisy readings only)
  inverse_truth.json    the true alpha, kept apart so a model cannot see it

The CSV deliberately has no alpha and no clean temperatures. Only evaluation code
should read the truth file.
"""
import json
from pathlib import Path

from data.generate_sensors import NOISE_STD, SEED, generate

TRUE_ALPHA = 0.015  # different from the 0.01 used in the forward problem


def generate_inverse(true_alpha=TRUE_ALPHA, seed=SEED, noise_std=NOISE_STD):
    """Noisy sensor readings from a rod whose diffusivity is `true_alpha`."""
    df = generate(seed=seed, noise_std=noise_std, alpha=true_alpha)
    return df[["x", "t", "temperature"]]


def write_files(directory="data/raw", true_alpha=TRUE_ALPHA, seed=SEED, noise_std=NOISE_STD):
    """Save the readings and the truth file. Returns (csv_path, truth_path)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "inverse_sensors.csv"
    truth_path = directory / "inverse_truth.json"
    generate_inverse(true_alpha, seed, noise_std).to_csv(csv_path, index=False)
    truth_path.write_text(json.dumps({"true_alpha": true_alpha, "seed": seed, "noise_std": noise_std}))
    return csv_path, truth_path


if __name__ == "__main__":
    csv_path, truth_path = write_files()
    print(f"Saved readings to {csv_path}")
    print(f"Saved the hidden true value to {truth_path} (do not give this to the model)")

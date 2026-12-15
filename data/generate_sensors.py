"""Make mock sensor readings from the 1D heat solver.

Run from the project root:  python -m data.generate_sensors
Writes data/raw/sensors.csv (clean and noisy temperature at a few sensor positions).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from solver.heat1d import vectorized_solver

ALPHA = 0.01
N_POINTS = 101
T_END = 1.0
SENSOR_X = (0.1, 0.3, 0.5, 0.7, 0.9)
NOISE_STD = 0.02
SEED = 42
STEPS_PER_READING = 10


def generate(seed=SEED, noise_std=NOISE_STD, alpha=ALPHA):
    """Return a DataFrame with columns x, t, temperature_clean, temperature.

    `alpha` is the thermal diffusivity used by the solver.
    """
    x = np.linspace(0.0, 1.0, N_POINTS)
    dx = x[1] - x[0]
    steps = int(np.ceil(T_END / (0.4 * dx**2 / alpha)))
    dt = T_END / steps

    sensor_idx = [int(round(sx / dx)) for sx in SENSOR_X]
    u = np.sin(np.pi * x)  # starting temperature: a smooth hump

    rows = [(x[i], 0.0, u[i]) for i in sensor_idx]
    for k in range(1, steps // STEPS_PER_READING + 1):
        u = vectorized_solver(u, alpha, dx, dt, STEPS_PER_READING)  # continue from last state
        t = k * STEPS_PER_READING * dt
        rows += [(x[i], t, u[i]) for i in sensor_idx]

    df = pd.DataFrame(rows, columns=["x", "t", "temperature_clean"])
    rng = np.random.default_rng(seed)  # fixed seed -> same noise every run
    df["temperature"] = df["temperature_clean"] + rng.normal(0.0, noise_std, len(df))
    return df


if __name__ == "__main__":
    out = Path("data/raw/sensors.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} readings to {out}")

"""Plot clean vs noisy sensor readings. Run: python -m data.plot_sensors
Saves docs/sensor_readings.png.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt

from data.generate_sensors import generate

if __name__ == "__main__":
    df = generate()
    xs = sorted(df["x"].unique())
    fig, axes = plt.subplots(len(xs), 1, figsize=(7, 2 * len(xs)), sharex=True)
    for ax, x in zip(axes, xs):
        d = df[df["x"] == x]
        ax.plot(d["t"], d["temperature_clean"], color="black", label="clean")
        ax.scatter(d["t"], d["temperature"], s=12, color="tab:red", label="noisy")
        ax.set_ylabel(f"x = {x:.1f}")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("time")
    fig.suptitle("Mock sensor readings (clean vs noisy)")
    fig.tight_layout()
    out = Path("docs/sensor_readings.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")

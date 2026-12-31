"""Audit Role A's training histories: had training finished, and which loss term is left over?

Also tests the 27 Dec hypothesis that alpha is 4% low because training stopped too early:
was alpha still moving towards the true value in the last epochs?
Run: python -m evaluation.training_audit
Saves docs/training_audit.png.
"""
from pathlib import Path

import numpy as np

HIST = Path("AeroTwin/outputs/metrics")
LOSS_TERMS = ("data_loss", "physics_loss", "initial_loss", "boundary_loss")


def load_history(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def tail_change(values, frac=0.1):
    """Relative change over the last `frac` of epochs: (end - start) / |start|.
    About 0 means the curve has flattened out (training has converged)."""
    values = np.asarray(values, dtype=float)
    n = max(2, int(len(values) * frac))
    start, end = values[-n], values[-1]
    if start == 0:
        raise ValueError("start value is zero, relative change undefined")
    return float((end - start) / abs(start))


def dominant_term(hist, terms=LOSS_TERMS):
    """(name, share) of the loss term that is largest at the final epoch."""
    final = {t: float(hist[t][-1]) for t in terms if t in hist.dtype.names}
    name = max(final, key=final.get)
    return name, final[name] / sum(final.values())


def alpha_trend(hist, frac=0.1):
    """Slope of alpha per epoch over the last `frac` of training, and how many more epochs that
    slope would need to reach the true alpha (inf if it is moving away or flat)."""
    epochs, alpha = hist["epoch"].astype(float), hist["alpha_estimated"].astype(float)
    n = max(2, int(len(alpha) * frac))
    slope = float(np.polyfit(epochs[-n:], alpha[-n:], 1)[0])
    gap = float(hist["alpha_true"][-1] - alpha[-1])
    more = gap / slope if slope != 0 and np.sign(slope) == np.sign(gap) else float("inf")
    return slope, more


def plot(pinn, inverse, out="docs/training_audit.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for t in LOSS_TERMS:
        ax1.plot(pinn["epoch"], pinn[t], label=t.replace("_loss", ""), lw=1)
    ax1.set_yscale("log")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("Custom PINN loss terms")
    ax1.legend(frameon=False, fontsize=8)
    ax2.plot(inverse["epoch"], inverse["alpha_estimated"], label="estimated")
    ax2.axhline(inverse["alpha_true"][-1], color="black", ls="--", lw=1, label="true")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("alpha")
    ax2.set_title("Inverse PINN: alpha during training")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    pinn = load_history(HIST / "pinn_history.csv")
    inverse = load_history(HIST / "inverse_pinn_history.csv")
    for name, h in (("Custom PINN", pinn), ("Inverse PINN", inverse)):
        term, share = dominant_term(h)
        print(f"{name}: {len(h)} epochs, total loss changed {100 * tail_change(h['total_loss']):+.1f}% "
              f"in the last 10%; largest term at the end: {term} ({100 * share:.0f}%)")
    slope, more = alpha_trend(inverse)
    print(f"Inverse PINN alpha: final {inverse['alpha_estimated'][-1]:.5f}, slope {slope:+.2e} per epoch, "
          f"about {more:,.0f} more epochs to reach the true value at that rate")
    print(f"Saved {plot(pinn, inverse)}")

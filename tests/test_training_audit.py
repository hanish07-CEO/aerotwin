import numpy as np
import pytest

from evaluation.training_audit import alpha_trend, dominant_term, load_history, plot, tail_change


def history(tmp_path, header, rows):
    p = tmp_path / "h.csv"
    p.write_text(header + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return load_history(p)


def test_tail_change_flat_and_falling():
    assert tail_change([5, 4, 3, 2, 2, 2, 2, 2, 2, 2], frac=0.3) == pytest.approx(0.0)
    assert tail_change([10, 8, 6, 4], frac=0.5) == pytest.approx(-1 / 3)


def test_tail_change_rejects_zero_start():
    with pytest.raises(ValueError):
        tail_change([1, 0, 0, 1], frac=0.5)


def test_dominant_term(tmp_path):
    h = history(tmp_path, "epoch,data_loss,physics_loss,initial_loss,boundary_loss",
                [(1, 1, 1, 1, 1), (2, 0.1, 0.1, 0.6, 0.2)])
    name, share = dominant_term(h)
    assert name == "initial_loss" and share == pytest.approx(0.6)


def test_alpha_trend_counts_remaining_epochs(tmp_path):
    rows = [(e, 0.04 + 0.0001 * e, 0.05) for e in range(1, 11)]  # +1e-4 per epoch, ends at 0.041
    slope, more = alpha_trend(history(tmp_path, "epoch,alpha_estimated,alpha_true", rows), frac=0.5)
    assert slope == pytest.approx(1e-4) and more == pytest.approx(90)


def test_alpha_moving_away_never_arrives(tmp_path):
    rows = [(e, 0.045 - 0.0001 * e, 0.05) for e in range(1, 11)]
    _, more = alpha_trend(history(tmp_path, "epoch,alpha_estimated,alpha_true", rows), frac=0.5)
    assert more == float("inf")


def test_plot_writes_png(tmp_path):
    p = history(tmp_path, "epoch,data_loss,physics_loss,initial_loss,boundary_loss",
                [(1, 1, 1, 1, 1), (2, 0.5, 0.5, 0.5, 0.5)])
    inv = np.array([(1, 0.1, 0.05), (2, 0.06, 0.05)],
                   dtype=[("epoch", float), ("alpha_estimated", float), ("alpha_true", float)])
    out = plot(p, inv, out=tmp_path / "a.png")
    assert out.read_bytes()[:4] == b"\x89PNG"

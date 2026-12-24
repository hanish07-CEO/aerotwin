import numpy as np
import pytest

from evaluation.error_map import error_grid, plot, worst_point
from evaluation.score_predictions import load_predictions


def make_csv(path):
    """2x2 grid at t = 0 and t = 1. Error is +5 at (x=1, y=0) at t = 0, else 0 or -1."""
    rows = []
    for t in (0.0, 1.0):
        for y in (0.0, 1.0):
            for x in (0.0, 1.0):
                err = 5.0 if (t == 0 and x == 1 and y == 0) else (-1.0 if t == 1 else 0.0)
                rows.append((x, y, t, 300.0, 300.0 + err))
    path.write_text("x,y,t,T_true,T_pred\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return load_predictions(path)


def test_error_grid_puts_values_in_the_right_cell(tmp_path):
    xs, ys, err, t_used = error_grid(make_csv(tmp_path / "p.csv"), 0.0)
    assert t_used == 0.0 and err.shape == (2, 2)
    assert err[0, 1] == 5.0 and np.count_nonzero(err) == 1  # row = y index, column = x index


def test_nearest_time_is_used(tmp_path):
    _, _, err, t_used = error_grid(make_csv(tmp_path / "p.csv"), 0.8)
    assert t_used == 1.0 and np.all(err == -1.0)


def test_worst_point(tmp_path):
    x, y, e = worst_point(*error_grid(make_csv(tmp_path / "p.csv"), 0.0)[:3])
    assert (x, y, e) == (1.0, 0.0, pytest.approx(5.0))


def test_plot_writes_a_png(tmp_path):
    out = plot(make_csv(tmp_path / "p.csv"), "toy", out_dir=tmp_path)
    assert out.name == "error_map_toy.png" and out.read_bytes()[:4] == b"\x89PNG"

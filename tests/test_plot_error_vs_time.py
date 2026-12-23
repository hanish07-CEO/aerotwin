import numpy as np
import pytest

from evaluation.plot_error_vs_time import plot, rmse_by_time
from evaluation.score_predictions import load_predictions


def write_csv(path, rows):
    path.write_text("x,y,t,T_true,T_pred\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return path


def test_rmse_by_time_is_sorted_and_correct(tmp_path):
    rows = [(0, 0, 1.0, 300, 303), (1, 0, 1.0, 300, 297), (0, 0, 0.0, 300, 310)]
    times, errs = rmse_by_time(load_predictions(write_csv(tmp_path / "p.csv", rows)))
    np.testing.assert_array_equal(times, [0.0, 1.0])
    assert errs[0] == pytest.approx(10) and errs[1] == pytest.approx(3)


def test_perfect_model_has_zero_error_everywhere(tmp_path):
    rows = [(0, 0, t, 300, 300) for t in (0.0, 0.5, 1.0)]
    _, errs = rmse_by_time(load_predictions(write_csv(tmp_path / "p.csv", rows)))
    assert np.all(errs == 0)


def test_plot_writes_a_png(tmp_path):
    out = plot({"a": (np.array([0, 1]), np.array([1.0, 2.0]))}, out=tmp_path / "e.png")
    assert out.exists() and out.read_bytes()[:4] == b"\x89PNG"

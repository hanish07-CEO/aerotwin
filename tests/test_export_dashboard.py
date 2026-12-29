import numpy as np
import pytest

from evaluation.export_dashboard import build, load_metrics

DTYPE = [(c, float) for c in ("x", "y", "t", "T_true", "T_pred")]


def table():
    """5x5 grid, 5 times; every value encodes its own position, in shuffled row order."""
    g = np.linspace(0, 1, 5)
    rows = [(x, y, t, 100 * t + 10 * x + y, 100 * t + 10 * x + y + 1)
            for t in g for x in g for y in g]
    data = np.array(rows, dtype=DTYPE)
    return data[np.random.default_rng(0).permutation(len(data))]


def test_values_land_at_the_right_time_x_y():
    out = build(table(), space_step=2, time_step=4)
    assert out["times"] == [0, 1] and out["x"] == [0, 0.5, 1]
    assert out["pinn"][1][1][2] == pytest.approx(100 + 5 + 1 + 1)
    assert out["solver"][1][1][2] == pytest.approx(100 + 5 + 1)


def test_series_is_the_centre_point():
    assert build(table())["series"][-1] == {"time": 1, "pinn": 106.5, "solver": 105.5}


def test_incomplete_grid_is_rejected():
    with pytest.raises(ValueError, match="full"):
        build(table()[1:])


def test_metrics_keep_model_names(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("model,mae,rmse,relative_l2,max_error,training_time_sec,alpha_true\n"
                 "PINN,1,2,3,4,5,\n")
    assert load_metrics(f) == [{"model": "PINN", "mae": 1, "rmse": 2, "relative_l2": 3,
                                "max_error": 4, "training_time_sec": 5}]

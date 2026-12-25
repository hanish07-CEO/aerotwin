import numpy as np
import pytest

from evaluation.residual_vs_error import correlation, load_residual_summary, match_times, plot


def test_correlation_of_matching_and_opposite_series():
    a = np.array([1.0, 2.0, 3.0])
    assert correlation(a, 2 * a + 5) == pytest.approx(1.0)
    assert correlation(a, -a) == pytest.approx(-1.0)


def test_correlation_needs_variation():
    with pytest.raises(ValueError):
        correlation([1.0, 1.0], [2.0, 3.0])


def test_match_times_keeps_only_shared_times():
    times, a, b = match_times(np.array([0.0, 0.5, 1.0]), np.array([1, 2, 3.0]),
                              np.array([1.0, 0.0]), np.array([30, 10.0]))
    np.testing.assert_array_equal(times, [0.0, 1.0])
    np.testing.assert_array_equal(a, [1, 3])
    np.testing.assert_array_equal(b, [10, 30])


def test_load_residual_summary(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("t,residual_mae,residual_rmse,residual_max\n0.0,1,2,3\n0.5,0.5,1,2\n")
    d = load_residual_summary(p)
    assert list(d["residual_rmse"]) == [2.0, 1.0]


def test_load_rejects_missing_column(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("t,residual_mae\n0.0,1\n")
    with pytest.raises(ValueError):
        load_residual_summary(p)


def test_plot_writes_png(tmp_path):
    out = plot(np.array([0, 1, 2.0]), np.array([3, 2, 1.0]), np.array([5, 4, 2.0]), out=tmp_path / "r.png")
    assert out.read_bytes()[:4] == b"\x89PNG"

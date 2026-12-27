import numpy as np
import pytest

from evaluation.alpha_bias import bias_by_noise, confidence_interval, format_table, load_results, noise_trend


def write(path, rows):
    path.write_text("alpha_true,alpha_estimated,noise_level\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return load_results(path)


def test_confidence_interval_is_centred_and_uses_t():
    mean, low, high = confidence_interval([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    # t(0.975, df=2) = 4.303, std = 1, n = 3
    assert high - mean == pytest.approx(4.303 / np.sqrt(3), rel=1e-3)
    assert mean - low == pytest.approx(high - mean)


def test_single_run_is_rejected():
    with pytest.raises(ValueError):
        confidence_interval([1.0])


def test_clear_bias_is_flagged(tmp_path):
    data = write(tmp_path / "r.csv", [(0.05, 0.040, 0.0), (0.05, 0.0401, 0.0), (0.05, 0.0399, 0.0)])
    (row,) = bias_by_noise(data)
    assert row["significant"] and row["rel_bias"] == pytest.approx(-0.2, rel=1e-3)


def test_unbiased_spread_is_not_flagged(tmp_path):
    data = write(tmp_path / "r.csv", [(0.05, 0.048, 0.0), (0.05, 0.050, 0.0), (0.05, 0.052, 0.0)])
    assert not bias_by_noise(data)[0]["significant"]


def test_noise_trend_slope():
    rows = [{"noise": 0.0, "rel_bias": 0.0}, {"noise": 0.1, "rel_bias": -0.1}]
    assert noise_trend(rows) == pytest.approx(-1.0)


def test_missing_column_is_rejected(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("alpha_true,alpha_estimated\n0.05,0.05\n")
    with pytest.raises(ValueError):
        load_results(p)


def test_table_row_per_noise_level(tmp_path):
    data = write(tmp_path / "r.csv", [(0.05, 0.05, 0.0), (0.05, 0.051, 0.0), (0.05, 0.05, 0.1), (0.05, 0.049, 0.1)])
    assert format_table(bias_by_noise(data), 0.05).count("\n") == 3

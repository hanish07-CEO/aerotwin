import json

import pytest

from evaluation.inverse_check import alpha_error, check_estimate, load_true_alpha


def test_perfect_estimate_has_zero_error():
    r = alpha_error(0.015, 0.015)
    assert r["abs_error"] == 0.0 and r["percent_error"] == 0.0 and r["is_physical"]


def test_ten_percent_over_estimate():
    r = alpha_error(0.011, 0.010)
    assert r["percent_error"] == pytest.approx(10.0)


def test_negative_estimate_is_flagged_unphysical():
    assert alpha_error(-0.01, 0.01)["is_physical"] is False


def test_nonpositive_truth_is_rejected():
    with pytest.raises(ValueError):
        alpha_error(0.01, 0.0)


def test_truth_file_is_read(tmp_path):
    f = tmp_path / "truth.json"
    f.write_text(json.dumps({"true_alpha": 0.02}))
    assert load_true_alpha(f) == 0.02
    assert check_estimate(0.02, f)["percent_error"] == 0.0

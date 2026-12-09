import numpy as np
import pytest

from evaluation.metrics import max_abs_error, relative_l2, rmse


def test_identical_inputs_give_zero():
    a = np.array([1.0, 2.0, 3.0])
    assert rmse(a, a) == 0.0
    assert max_abs_error(a, a) == 0.0
    assert relative_l2(a, a) == 0.0


def test_rmse_known_value():
    # errors are 3 and 4, so sqrt((9 + 16) / 2)
    assert rmse([3.0, 4.0], [0.0, 0.0]) == pytest.approx(np.sqrt(12.5))


def test_max_abs_error_known_value():
    assert max_abs_error([1.0, 5.0, 2.0], [1.0, 2.0, 2.0]) == 3.0


def test_relative_l2_of_zero_prediction_is_one():
    true = np.array([1.0, 2.0, 2.0])
    assert relative_l2(np.zeros(3), true) == pytest.approx(1.0)


def test_relative_l2_known_value():
    # ||[1, 1]|| / ||[3, 4]|| = sqrt(2) / 5
    assert relative_l2([4.0, 5.0], [3.0, 4.0]) == pytest.approx(np.sqrt(2) / 5)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0, 2.0, 3.0])


def test_all_zero_truth_is_rejected_for_relative_error():
    with pytest.raises(ValueError):
        relative_l2([1.0], [0.0])

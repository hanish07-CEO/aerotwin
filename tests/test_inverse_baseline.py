import pytest

from data.generate_inverse_data import generate_inverse
from evaluation.inverse_baseline import fit_alpha


def test_recovers_alpha_from_noise_free_data():
    df = generate_inverse(true_alpha=0.015, noise_std=0.0)
    assert fit_alpha(df) == pytest.approx(0.015, rel=0.01)


def test_recovers_a_different_alpha():
    df = generate_inverse(true_alpha=0.008, noise_std=0.0)
    assert fit_alpha(df) == pytest.approx(0.008, rel=0.01)


def test_recovers_alpha_from_noisy_data_within_ten_percent():
    df = generate_inverse(true_alpha=0.015)  # default noise of 0.02
    assert fit_alpha(df) == pytest.approx(0.015, rel=0.10)

import numpy as np
import pytest

from data.collocation import (
    make_training_set,
    sample_boundary,
    sample_collocation,
    sample_initial,
)


def test_collocation_shape_and_range():
    p = sample_collocation(500, t_end=2.0)
    assert p.shape == (500, 2)
    assert p[:, 0].min() >= 0.0 and p[:, 0].max() <= 1.0
    assert p[:, 1].min() >= 0.0 and p[:, 1].max() <= 2.0


def test_collocation_covers_the_domain_evenly():
    p = sample_collocation(5000)
    assert abs(p[:, 0].mean() - 0.5) < 0.03
    assert abs(p[:, 1].mean() - 0.5) < 0.03


def test_same_seed_same_points_different_seed_different_points():
    np.testing.assert_array_equal(sample_collocation(100, seed=5), sample_collocation(100, seed=5))
    assert not np.array_equal(sample_collocation(100, seed=5), sample_collocation(100, seed=6))


def test_boundary_points_sit_on_both_ends_with_zero_target():
    p, target = sample_boundary(100)
    assert set(np.unique(p[:, 0])) == {0.0, 1.0}
    assert (p[:, 0] == 0.0).sum() == (p[:, 0] == 1.0).sum() == 50
    assert np.all(target == 0.0)


def test_initial_points_are_at_time_zero_with_sine_target():
    p, target = sample_initial(100)
    assert np.all(p[:, 1] == 0.0)
    np.testing.assert_allclose(target, np.sin(np.pi * p[:, 0]))


def test_training_set_has_expected_sizes_and_keys():
    s = make_training_set(n_collocation=300, n_boundary=20, n_initial=30)
    assert s["collocation"].shape == (300, 2)
    assert s["boundary"].shape == (20, 2) and s["boundary_targets"].shape == (20,)
    assert s["initial"].shape == (30, 2) and s["initial_targets"].shape == (30,)


def test_groups_use_different_random_draws():
    s = make_training_set(n_collocation=50, n_boundary=50, n_initial=50)
    assert not np.array_equal(s["collocation"][:, 0], s["initial"][:, 0])


@pytest.mark.parametrize("bad", [0, -3, 2.5])
def test_bad_counts_are_rejected(bad):
    with pytest.raises(ValueError):
        sample_collocation(bad)

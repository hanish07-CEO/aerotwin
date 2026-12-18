import numpy as np
import pytest

from geometry.blade import area
from solver.blade_heat import blade_grid, heat_blade


def test_grid_is_square_and_mask_is_symmetric():
    X, Y, mask, dx = blade_grid(nx=101)
    assert np.allclose(np.diff(X[0]), dx) and np.allclose(np.diff(Y[:, 0]), dx)
    np.testing.assert_array_equal(mask, mask[::-1])  # NACA 0012 is symmetric about y = 0


def test_grid_edge_is_outside():
    _, _, mask, _ = blade_grid(nx=101)
    assert not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def test_inside_points_cover_the_blade_area():
    _, _, mask, dx = blade_grid(nx=401)
    assert mask.sum() * dx**2 == pytest.approx(area(), rel=0.05)


def test_too_small_grid_is_rejected():
    with pytest.raises(ValueError):
        blade_grid(nx=2)


def test_temperatures_stay_between_cold_and_hot():
    _, _, mask, u = heat_blade(0.5, nx=101)
    assert u.min() >= 0.0 and u.max() <= 1.0
    assert np.all(u[~mask] == 1.0)


def test_blade_warms_up_over_time():
    means = []
    for t_end in (0.2, 1.0, 3.0):
        _, _, mask, u = heat_blade(t_end, nx=101)
        means.append(u[mask].mean())
    assert means[0] < means[1] < means[2]


def test_blade_reaches_gas_temperature_eventually():
    _, _, mask, u = heat_blade(20.0, nx=61)
    assert u[mask].min() > 0.99


def test_thick_front_part_stays_coldest():
    X, _, mask, u = heat_blade(0.5, nx=101)
    coldest = np.argmin(np.where(mask, u, np.inf))
    assert X.ravel()[coldest] < 0.5  # the thickest part of NACA 0012 is near 30% of the chord

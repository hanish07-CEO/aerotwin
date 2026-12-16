import json

import numpy as np
import pytest

from geometry.blade import (
    airfoil_outline,
    area,
    contains,
    sample_inside,
    sample_surface,
    thickness,
    write_outline_json,
)


def test_outline_has_expected_points_and_order():
    pts = airfoil_outline(n=60)
    assert pts.shape == (120, 2)
    np.testing.assert_allclose(pts[0], [1.0, 0.0], atol=1e-12)    # trailing edge
    np.testing.assert_allclose(pts[60], [0.0, 0.0], atol=1e-12)   # leading edge


def test_thickness_is_12_percent_at_about_30_percent_chord():
    xs = np.linspace(0, 1, 2001)
    y = thickness(xs)
    assert 2 * y.max() == pytest.approx(0.12, abs=0.001)
    assert abs(xs[y.argmax()] - 0.30) < 0.02


def test_trailing_edge_is_closed():
    assert abs(float(thickness(1.0))) < 1e-12


def test_area_matches_known_value():
    assert area() == pytest.approx(0.0817, rel=0.01)
    assert area(chord=2.0) == pytest.approx(4 * area(), rel=1e-9)


def test_contains_clear_cases():
    pts = np.array([
        [0.3, 0.0],     # middle: inside
        [0.5, 0.05],    # inside (half-thickness there is about 0.053)
        [0.5, 0.06],    # just above the surface: outside
        [0.3, 0.1],     # well above: outside
        [-0.1, 0.0],    # in front of the nose: outside
        [1.1, 0.0],     # behind the tail: outside
        [0.001, 0.05],  # blade is very thin near the nose: outside
    ])
    np.testing.assert_array_equal(contains(pts), [True, True, False, False, False, False, False])


def test_outline_points_are_on_the_boundary():
    assert contains(airfoil_outline()).all()


def test_samples_are_inside_and_repeatable():
    p = sample_inside(500, seed=3)
    assert p.shape == (500, 2) and contains(p).all()
    np.testing.assert_array_equal(p, sample_inside(500, seed=3))
    assert not np.array_equal(p, sample_inside(500, seed=4))


def test_samples_are_spread_evenly_over_the_area():
    p = sample_inside(20000, seed=1)
    xs = np.linspace(0, 1, 20001)
    w = 2 * thickness(xs)
    centroid_x = np.trapezoid(xs * w, xs) / np.trapezoid(w, xs)
    assert p[:, 0].mean() == pytest.approx(centroid_x, abs=0.01)
    assert abs(p[:, 1].mean()) < 0.002  # symmetric top and bottom


def test_surface_points_lie_on_outline_on_both_sides():
    p = sample_surface(200)
    np.testing.assert_allclose(np.abs(p[:, 1]), thickness(p[:, 0]), atol=1e-12)
    assert (p[:, 1] > 0).sum() == (p[:, 1] < 0).sum() == 100


def test_chord_scaling():
    p = sample_inside(300, chord=2.0)
    assert contains(p, chord=2.0).all() and p[:, 0].max() > 1.0


def test_json_export_round_trip(tmp_path):
    path = write_outline_json(tmp_path / "b.json", n=30)
    data = json.loads(path.read_text())
    assert len(data["points"]) == 60
    np.testing.assert_allclose(data["points"], airfoil_outline(n=30), atol=1e-6)


@pytest.mark.parametrize("bad", [0, -2, 1.5])
def test_bad_counts_rejected(bad):
    with pytest.raises(ValueError):
        sample_inside(bad)


def test_bad_geometry_rejected():
    with pytest.raises(ValueError):
        airfoil_outline(t=0.0)

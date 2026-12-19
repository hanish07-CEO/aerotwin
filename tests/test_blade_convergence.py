import numpy as np
import pytest

from evaluation.blade_convergence import convergence_study, format_table, probe, probe_values


def test_probe_picks_nearest_grid_point():
    X, Y = np.meshgrid(np.linspace(0, 1, 11), np.linspace(-0.5, 0.5, 11))
    u = X + 10 * Y
    assert probe(X, Y, u, 0.31, 0.0) == pytest.approx(0.3)
    assert probe(X, Y, u, 0.5, 0.2) == pytest.approx(0.5 + 2.0)


def test_probe_values_are_between_cold_and_hot():
    vals = probe_values(51)
    assert vals.shape == (3,)
    assert np.all((vals >= 0.0) & (vals <= 1.0))


def test_error_shrinks_as_grid_gets_finer():
    rows = convergence_study(sizes=(51, 101), reference=201)
    assert rows[1]["error"] < rows[0]["error"]
    assert rows[0]["order"] is None and rows[1]["order"] > 0.5


def test_reference_against_itself_has_zero_error():
    rows = convergence_study(sizes=(81,), reference=81)
    assert rows[0]["error"] == 0.0


def test_table_has_one_line_per_grid():
    rows = convergence_study(sizes=(51, 101), reference=201)
    table = format_table(rows)
    assert table.count("\n") == 3
    assert "| 51 |" in table and "| 101 |" in table

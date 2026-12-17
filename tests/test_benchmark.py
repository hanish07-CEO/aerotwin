import numpy as np
import pytest

from evaluation.benchmark import benchmark_model, format_table, solver_sweep, time_call


def exact(x, t, alpha=0.01):
    return np.exp(-alpha * np.pi**2 * t) * np.sin(np.pi * x)


def test_time_call_counts_runs_and_returns_result():
    calls = []

    def fn(a, b=0):
        calls.append(1)
        return a + b

    stats = time_call(fn, 2, b=3, repeats=4, warmup=2)
    assert len(calls) == 6
    assert stats["result"] == 5
    assert stats["repeats"] == 4
    assert 0 <= stats["min_s"] <= stats["median_s"] <= stats["max_s"]


def test_time_call_calls_sync_after_every_run():
    synced = []
    time_call(lambda: None, repeats=3, warmup=1, sync=lambda: synced.append(1))
    assert len(synced) == 4


def test_sync_time_is_counted():
    import time as _time
    stats = time_call(lambda: None, repeats=2, warmup=0, sync=lambda: _time.sleep(0.02))
    assert stats["min_s"] >= 0.015


@pytest.mark.parametrize("bad", [{"repeats": 0}, {"repeats": 1.5}, {"warmup": -1}])
def test_time_call_rejects_bad_counts(bad):
    with pytest.raises(ValueError):
        time_call(lambda: None, **bad)


def test_solver_sweep_rows_and_accuracy():
    rows = solver_sweep(grid_sizes=(26, 51), repeats=1)
    names = [(r["solver"], r["n_points"]) for r in rows]
    assert names == [("loop_solver", 26), ("vectorized_solver", 26),
                     ("loop_solver", 51), ("vectorized_solver", 51)]
    for r in rows:
        assert r["max_error"] < 1e-3


def test_both_solvers_give_the_same_answer():
    rows = solver_sweep(grid_sizes=(26,), repeats=1)
    assert rows[0]["max_error"] == pytest.approx(rows[1]["max_error"], abs=1e-12)


def test_finer_grid_is_more_accurate():
    rows = solver_sweep(grid_sizes=(26, 101), include_loop=False, repeats=1)
    assert rows[1]["max_error"] < rows[0]["max_error"]


def test_loop_solver_skipped_above_limit():
    rows = solver_sweep(grid_sizes=(51,), loop_max_points=26, repeats=1)
    assert [r["solver"] for r in rows] == ["vectorized_solver"]


def test_benchmark_model_reports_speed_and_accuracy():
    row = benchmark_model(exact, name="exact", repeats=2)
    assert row["name"] == "exact"
    assert row["n_points"] > 0
    assert row["us_per_point"] > 0
    assert row["relative_l2"] < 1e-3


def test_format_table():
    text = format_table([{"a": 1, "b": 0.000123456}], ["a", "b"])
    assert text.splitlines() == ["| a | b |", "|---|---|", "| 1 | 0.000123 |"]

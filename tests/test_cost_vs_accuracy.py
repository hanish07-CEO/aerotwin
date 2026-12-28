import json

import pytest

from evaluation.cost_vs_accuracy import gain_per_minute, load_models, pareto_front, plot


def test_load_skips_reference_and_nan(tmp_path):
    p = tmp_path / "m.json"
    p.write_text('{"FD": {"rmse": 0.0, "training_time_sec": 0.0}, "A": {"rmse": 2.0, "training_time_sec": 60},'
                 ' "B": {"rmse": NaN, "training_time_sec": 10}}')
    assert load_models(p) == {"A": (60.0, 2.0)}


def test_pareto_front_drops_dominated_models():
    models = {"fast_bad": (10, 50.0), "slow_good": (1000, 5.0), "slow_bad": (1200, 9.0), "mid": (500, 5.0)}
    # mid beats slow_good (same accuracy, faster); slow_bad loses to mid on both
    assert pareto_front(models) == ["fast_bad", "mid"]


def test_identical_models_both_stay_on_front():
    assert pareto_front({"a": (1, 1.0), "b": (1, 1.0)}) == ["a", "b"]


def test_gain_per_minute():
    gains = gain_per_minute({"mlp": (60, 60.0), "pinn": (660, 10.0)}, "mlp")
    assert gains == {"pinn": pytest.approx(5.0)}  # 50 K better over 10 extra minutes


def test_plot_writes_png(tmp_path):
    out = plot({"a": (60, 2.0), "b": (600, 1.0)}, out=tmp_path / "c.png")
    assert out.read_bytes()[:4] == b"\x89PNG"

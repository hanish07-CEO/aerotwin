from evaluation.summary_report import render


def sample():
    return {
        "metrics_ok": (16, 16),
        "models": {"MLP": (12.0, 61.3), "PINN": (1320.0, 4.79)},
        "pareto": ["MLP", "PINN"],
        "residual_corr": 0.939,
        "worst_time": 0.0,
        "training": {"loss_tail": -0.023, "term": "initial_loss", "share": 0.38, "more_epochs": 18384.0},
        "experiments": {"best": "EXP_05", "best_rmse": 3.53, "base_rmse": 5.78, "unfair": 3, "total": 4},
        "alpha": {"true": 0.05, "mean": 0.0479, "low": 0.04756, "high": 0.04824, "rel_bias": -0.042, "runs": 12},
    }


def test_models_sorted_by_accuracy():
    text = render(sample())
    assert text.index("| PINN |") < text.index("| MLP |")
    assert "| PINN | 4.79 | 22.0 |" in text


def test_findings_contain_the_numbers():
    text = render(sample())
    assert "16 of 16" in text
    assert "MLP, PINN" in text
    assert "0.94" in text
    assert "-4.2% bias over 12 runs" in text


def test_has_seven_findings():
    text = render(sample())
    assert all(f"\n{i}. " in text for i in range(1, 8))


def test_training_and_experiment_findings():
    text = render(sample())
    assert "-2.3% in the last" in text and "18,384 more epochs" in text and "initial (38%)" in text
    assert "EXP_05 (3.53 K against 5.78 K" in text and "3 of 4 experiments" in text

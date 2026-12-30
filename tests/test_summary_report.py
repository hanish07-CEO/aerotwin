from evaluation.summary_report import render


def sample():
    return {
        "metrics_ok": (16, 16),
        "models": {"MLP": (12.0, 61.3), "PINN": (1320.0, 4.79)},
        "pareto": ["MLP", "PINN"],
        "residual_corr": 0.939,
        "worst_time": 0.0,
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


def test_has_five_findings():
    text = render(sample())
    assert all(f"\n{i}. " in text for i in range(1, 6))

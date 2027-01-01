import pytest

from evaluation.experiment_review import changes, format_table, load_experiments, parse_config, review


def test_parse_config_keeps_lists_and_tuples_whole():
    cfg = parse_config("layers=[64, 64, 64], lr=0.001, w=(1.0,2.0), lbfgs=False, seed=42")
    assert cfg == {"layers": "[64, 64, 64]", "lr": "0.001", "w": "(1.0,2.0)", "lbfgs": "False", "seed": "42"}


def test_changes_lists_only_differences():
    assert changes({"lr": "0.001", "seed": "42"}, {"lr": "0.0005", "seed": "42"}) == {"lr": ("0.001", "0.0005")}


def write(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text(
        "experiment_id,configuration,training_time_sec,rmse_K\n"
        'BASE,"lr=0.001, seed=42",100,10.0\n'
        'ONE,"lr=0.0005, seed=42",150,8.0\n'
        'TWO,"lr=0.0005, seed=7",50,12.0\n'
    )
    return load_experiments(p)


def test_review_marks_fair_and_unfair(tmp_path):
    res = {r["id"]: r for r in review(write(tmp_path))}
    assert res["ONE"]["fair"] and not res["TWO"]["fair"]
    assert res["ONE"]["rmse_change"] == pytest.approx(-0.2)
    assert res["TWO"]["time_change"] == pytest.approx(-0.5)


def test_table_row_per_experiment(tmp_path):
    table = format_table(review(write(tmp_path)))
    assert table.count("\n") == 3
    assert "| TWO | lr: 0.001 -> 0.0005; seed: 42 -> 7 | +20% | -50% | NO |" in table

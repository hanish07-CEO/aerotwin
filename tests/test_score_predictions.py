import numpy as np
import pytest

from evaluation.score_predictions import format_table, load_predictions, score


def write_csv(path, rows, header="x,y,t,T_true,T_pred"):
    path.write_text(header + "\n" + "\n".join(",".join(str(v) for v in r) for r in rows) + "\n")
    return path


def test_perfect_model_scores_zero(tmp_path):
    rows = [(0, 0, t, 300 + t, 300 + t) for t in (0.0, 0.5, 1.0)]
    s = score(load_predictions(write_csv(tmp_path / "p.csv", rows)))
    assert s["points"] == 3 and s["rmse"] == 0 and s["max_abs_error"] == 0 and s["relative_l2"] == 0


def test_metrics_match_hand_calculation(tmp_path):
    rows = [(0, 0, 0.0, 300, 302), (0, 0, 1.0, 300, 296)]  # errors +2 and -4
    s = score(load_predictions(write_csv(tmp_path / "p.csv", rows)))
    assert s["rmse"] == pytest.approx(np.sqrt((4 + 16) / 2))
    assert s["max_abs_error"] == pytest.approx(4)


def test_worst_time_is_found(tmp_path):
    rows = [(0, 0, 0.0, 300, 300), (0, 0, 0.5, 300, 310), (0, 0, 1.0, 300, 301)]
    s = score(load_predictions(write_csv(tmp_path / "p.csv", rows)))
    assert s["worst_time"] == 0.5 and s["worst_time_rmse"] == pytest.approx(10)


def test_missing_column_is_rejected(tmp_path):
    path = write_csv(tmp_path / "p.csv", [(0, 0, 0.0, 300)], header="x,y,t,T_true")
    with pytest.raises(ValueError):
        load_predictions(path)


def test_table_has_one_row_per_model(tmp_path):
    rows = [(0, 0, 0.0, 300, 301)]
    s = score(load_predictions(write_csv(tmp_path / "p.csv", rows)))
    table = format_table({"pinn": s, "mlp": s})
    assert table.count("\n") == 3 and "| pinn |" in table

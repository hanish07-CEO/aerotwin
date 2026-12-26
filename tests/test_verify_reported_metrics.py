import json

import numpy as np
import pytest

from evaluation.verify_reported_metrics import compare, format_table, recompute, verify
from evaluation.score_predictions import load_predictions


def write_preds(path):
    # errors: +3 and -4
    path.write_text("x,y,t,T_true,T_pred\n0,0,0,300,303\n1,0,0,400,396\n")
    return path


def test_recompute_matches_hand_values(tmp_path):
    m = recompute(load_predictions(write_preds(tmp_path / "p.csv")))
    assert m["mae"] == pytest.approx(3.5)
    assert m["rmse"] == pytest.approx(np.sqrt(12.5))
    assert m["max_error"] == pytest.approx(4)
    assert m["relative_l2"] == pytest.approx(5 / np.sqrt(300**2 + 400**2))


def test_compare_flags_wrong_and_missing_numbers():
    rows = compare({"mae": 1.0, "rmse": 2.5}, {"mae": 1.0, "rmse": 2.0, "max_error": 3.0})
    assert [ok for *_, ok in rows] == [True, False, False]


def test_compare_allows_tiny_rounding():
    assert compare({"rmse": 2.0001}, {"rmse": 2.0})[0][3]


def test_verify_end_to_end(tmp_path):
    preds = tmp_path / "predictions"
    preds.mkdir()
    write_preds(preds / "pinn_predictions.csv")
    good = recompute(load_predictions(preds / "pinn_predictions.csv"))
    metrics = tmp_path / "m.json"
    metrics.write_text(json.dumps({"Custom_PINN": {**good, "rmse": 99.0}}))
    results = verify(metrics, preds)
    assert list(results) == ["Custom_PINN"]  # models without a CSV are skipped
    oks = {k: ok for k, _, _, ok in results["Custom_PINN"]}
    assert oks == {"mae": True, "rmse": False, "relative_l2": True, "max_error": True}
    assert "| Custom_PINN | rmse | 99 |" in format_table(results)

import json

import numpy as np

from data.generate_inverse_data import TRUE_ALPHA, generate_inverse, write_files


def test_columns_hide_alpha_and_clean_values():
    df = generate_inverse()
    assert list(df.columns) == ["x", "t", "temperature"]


def test_same_seed_same_data():
    np.testing.assert_array_equal(generate_inverse(seed=1)["temperature"],
                                  generate_inverse(seed=1)["temperature"])


def test_different_alpha_changes_the_data():
    slow = generate_inverse(true_alpha=0.005, noise_std=0.0)
    fast = generate_inverse(true_alpha=0.03, noise_std=0.0)
    last_slow = slow[np.isclose(slow["x"], 0.5)]["temperature"].iloc[-1]
    last_fast = fast[np.isclose(fast["x"], 0.5)]["temperature"].iloc[-1]
    assert last_fast < last_slow  # heat spreads faster, so the middle cools more


def test_written_files_keep_truth_separate(tmp_path):
    csv_path, truth_path = write_files(tmp_path)
    assert "alpha" not in csv_path.read_text().lower()
    assert json.loads(truth_path.read_text())["true_alpha"] == TRUE_ALPHA

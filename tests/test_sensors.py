import numpy as np

from data.generate_sensors import SENSOR_X, generate


def test_columns_and_row_count():
    df = generate()
    assert list(df.columns) == ["x", "t", "temperature_clean", "temperature"]
    assert len(df) % len(SENSOR_X) == 0
    assert df["x"].nunique() == len(SENSOR_X)


def test_same_seed_gives_same_data():
    np.testing.assert_array_equal(generate(seed=1)["temperature"], generate(seed=1)["temperature"])


def test_noise_is_small():
    df = generate()
    assert np.abs(df["temperature"] - df["temperature_clean"]).max() < 0.15


def test_clean_data_cools_down():
    mid = generate()
    mid = mid[np.isclose(mid["x"], 0.5)]
    assert mid["temperature_clean"].iloc[-1] < mid["temperature_clean"].iloc[0]

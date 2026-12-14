from time_series_forecasting.data import get_split_boundaries

def test_get_split_boundaries_default():
    data_length = 17420
    train_ratio = 0.7
    val_ratio = 0.15

    train_end, val_end, test_end = get_split_boundaries(data_length)

    assert train_end == 12194
    assert val_end == 14807
    assert test_end == 17420
    
def test_get_split_boundaries_custom_ratios():
    data_length = 1000
    train_ratio = 0.6
    val_ratio = 0.2

    train_end, val_end, test_end = get_split_boundaries(data_length, train_ratio, val_ratio)

    assert train_end == 600
    assert val_end == 800
    assert test_end == 1000

def test_get_split_boundaries_roundings():
    data_length = 11
    train_ratio = 0.7
    val_ratio = 0.15

    train_end, val_end, test_end = get_split_boundaries(data_length, train_ratio, val_ratio)

    assert train_end == 7
    assert val_end == 9
    assert test_end == 11


import pytest
from time_series_forecasting.data import get_split_starts, get_window_indices

@pytest.mark.parametrize(
    "train_end, val_end, test_end, lookback, horizon, expected",
    [
        
        (12194, 14807, 17420, 168, 24, 
         (range(0, 12194 - 168 - 24 + 1), 
          range(12194 - 168, 14807 - 168 - 24 + 1), 
          range(14807 - 168, 17420 - 168 - 24 + 1))),
        
        (10, 16, 22, 3, 2, 
         (range(0, 10 - 3 - 2 + 1), 
          range(10 - 3, 16 - 3 - 2 + 1),
          range(16 - 3, 22 - 3 - 2 + 1)))
    ]
)
def test_get_split_starts(train_end, val_end, test_end, lookback, horizon, expected):
    result = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    
    result_as_list = [list(r) for r in result]
    expected_as_list = [list(r) for r in expected]
    
    assert result_as_list == expected_as_list

def test_validation_first_window():

    train_end = 10
    val_end = 16
    test_end = 22
    lookback = 3
    horizon = 2
    
    train_starts, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    
    assert val_starts[0] + lookback == train_end
    input_start, input_end, output_start, output_end = get_window_indices(val_starts[0], lookback, horizon)
    assert input_start == 7
    assert input_end == 10
    assert output_start == 10
    assert output_end == 12

def test_test_first_window():
    
    train_end = 10
    val_end = 16
    test_end = 22
    lookback = 3
    horizon = 2

    train_starts, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    
    assert test_starts[0] + lookback == val_end
    input_start, input_end, output_start, output_end = get_window_indices(test_starts[0], lookback, horizon)
    assert input_start == 13
    assert input_end == 16
    assert output_start == 16
    assert output_end == 18

def test_get_window_indices_1():
    input_start = 0
    lookback = 168
    horizon = 24

    input_start, input_end, output_start, output_end = get_window_indices(input_start, lookback, horizon)

    assert input_start == 0
    assert input_end == 168
    assert output_start == 168
    assert output_end == 192

def test_get_window_indices_2():
    input_start = 100
    lookback = 3
    horizon = 2

    input_start, input_end, output_start, output_end = get_window_indices(input_start, lookback, horizon)

    assert input_start == 100
    assert input_end == 103
    assert output_start == 103
    assert output_end == 105

def test_get_window_indices_3():
    input_start = 50
    lookback = 5
    horizon = 10

    input_start, input_end, output_start, output_end = get_window_indices(input_start, lookback, horizon)

    assert input_end - input_start == lookback
    assert output_end - output_start == horizon
    assert output_start == input_end


import numpy as np
from time_series_forecasting.data import make_windows

def test_make_windows():
    values = np.arange(10)
    starts = [0, 3]
    lookback = 3
    horizon = 2
    
    X_expected = np.array([[0, 1, 2], [3, 4, 5]])
    Y_expected = np.array([[3, 4], [6, 7]])
    
    X, Y = make_windows(values, starts, lookback, horizon)
    assert X.shape == X_expected.shape, f"Expected shape {X_expected.shape}, but got {X.shape}"
    assert Y.shape == Y_expected.shape, f"Expected shape {Y_expected.shape}, but got {Y.shape}"
    assert np.array_equal(X, X_expected), f"Expected {X_expected}, but got {X}"
    assert np.array_equal(Y, Y_expected), f"Expected {Y_expected}, but got {Y}"
    assert np.array_equal(X[0], values[0:3]), f"Expected {values[0:3]}, but got {X[0]}"
    assert np.array_equal(Y[0], values[3:5]), f"Expected {values[3:5]}, but got {Y[0]}"
    assert np.array_equal(X[1], values[3:6]), f"Expected {values[3:6]}, but got {X[1]}"
    assert np.array_equal(Y[1], values[6:8]), f"Expected {values[6:8]}, but got {Y[1]}"

def test_make_windows_edge_case():
    values = np.arange(10)
    starts = []
    lookback = 3
    horizon = 2
    
    X, Y = make_windows(values, starts, lookback, horizon)
    assert X.shape == (0, 3), f"Expected shape (0, 3), but got {X.shape}"
    assert Y.shape == (0, 2), f"Expected shape (0, 2), but got {Y.shape}"

import pandas as pd
from time_series_forecasting.data import load_dataset

def test_load_dataset(tmp_path):
    
    test_csv_path = tmp_path / "test_dataset.csv"
    test_data = {
        "date": pd.date_range(start="2023-01-01", periods=5, freq="D"),
        "OT": [1, 2, 3, 4, 5]
    }
    test_df = pd.DataFrame(test_data)
    test_df.to_csv(test_csv_path, index=False)

    loaded_df = load_dataset(test_csv_path)

    assert isinstance(loaded_df, pd.DataFrame), "Loaded data is not a DataFrame"
    assert loaded_df.shape == test_df.shape, f"Expected shape {test_df.shape}, but got {loaded_df.shape}"
    assert all(loaded_df.columns == test_df.columns), f"Expected columns {test_df.columns}, but got {loaded_df.columns}"
    assert all(loaded_df["date"] == test_df["date"]), "Date column does not match"
    assert all(loaded_df["OT"] == test_df["OT"]), "OT column does not match"


def test_load_dataset_date_conversion(tmp_path):
    test_csv_path = tmp_path / "test_dataset.csv"
    test_data = {
        "timestamp": ["2023-01-01", "2023-01-02", "2023-01-03"],
        "OT": [1, 2, 3]
    }
    test_df = pd.DataFrame(test_data)
    test_df.to_csv(test_csv_path, index=False)

    loaded_df = load_dataset(test_csv_path, date_column="timestamp")
    
    assert pd.api.types.is_datetime64_any_dtype(loaded_df["timestamp"]), "Date column was not converted to datetime"
    assert loaded_df["timestamp"].iloc[0] == pd.Timestamp("2023-01-01")
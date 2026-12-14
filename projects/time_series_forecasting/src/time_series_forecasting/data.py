from pathlib import Path
import pandas as pd
import numpy as np
from collections.abc import Iterable
#读取数据集
def load_dataset(
        path: str | Path,
        date_column: str = "date",
    ) -> pd.DataFrame:
    """
    Load a dataset from a CSV file and convert the specified column to datetime.

    Args:
        path (str | Path): The path to the CSV file.
        date_column (str): The name of the column to convert to datetime. Default is "date".

    Returns:
        pd.DataFrame: The loaded DataFrame with the specified column converted to datetime.
    """
    df = pd.read_csv(path)
    df[date_column] = pd.to_datetime(df[date_column])
    return df

#划分数据集边界
def get_split_boundaries(
        data_length: int, 
        train_ratio: float  = 0.7, 
        val_ratio: float = 0.15
    ) -> tuple[int, int, int]:
    """
    Get the boundaries for train, validation, and test splits based on the data length and specified ratios.

    Args:
        data_length (int): The total length of the dataset.
        train_ratio (float): The ratio of the dataset to be used for training. Default is 0.7.
        val_ratio (float): The ratio of the dataset to be used for validation. Default is 0.15.

    Returns:
        tuple[int, int, int]: A tuple containing the indices for the end of the training set,
                              the end of the validation set, and the end of the test set.
    """
    train_end = int(data_length * train_ratio)
    val_end = int(data_length * (train_ratio + val_ratio))
    test_end = data_length

    return train_end, val_end, test_end

#划分数据集起点
def get_split_starts(
        train_end: int,
        val_end: int,
        test_end: int,
        lookback: int,
        horizon: int,
    ) -> tuple[range, range, range]:
    """
    Get the starting indices for train, validation, and test splits based on the end indices and specified lookback and horizon.

    Args:
        train_end (int): The index for the end of the training set.
        val_end (int): The index for the end of the validation set.
        test_end (int): The index for the end of the test set.
        lookback (int): The number of time steps to look back for input features.
        horizon (int): The number of time steps to predict.

    Returns:
        tuple[range, range, range]: A tuple containing ranges for the starting indices of the training, validation, and test sets.
    """
    train_starts = range(0, train_end - lookback - horizon + 1)
    val_starts = range(train_end - lookback, val_end - lookback - horizon + 1)
    test_starts = range(val_end - lookback, test_end - lookback - horizon + 1)

    return train_starts, val_starts, test_starts

#获取窗口索引 左闭右开
def get_window_indices(
        input_start: int, 
        lookback: int, 
        horizon: int
    ) -> tuple[int, int, int, int]:
    """
    Get the indices for the input and output windows based on the input start index, lookback, and horizon.

    Args:
        input_start (int): The starting index for the input window.
        lookback (int): The number of time steps to look back for input features.
        horizon (int): The number of time steps to predict.

    Returns:
        tuple[int, int, int, int]: A tuple containing the starting and ending indices for the input and output windows.
    """
    input_end = input_start + lookback
    output_start = input_end
    output_end = output_start + horizon

    return input_start, input_end, output_start, output_end

#滑动窗口数据集构造
def make_windows(
        values: np.ndarray,
        starts: Iterable[int],
        lookback: int,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate input and output windows based on the provided starting indices, lookback, and horizon.

    Args:
        values (np.ndarray): The data values to create windows from.
        starts (Iterable[int]): The starting indices for the windows.
        lookback (int): The number of time steps to look back for input features.
        horizon (int): The number of time steps to predict.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing the input and output windows as NumPy arrays.
    """
    X = []
    Y = []
    for start in starts:
        input_start, input_end, output_start, output_end = get_window_indices(start, lookback, horizon)
        X.append(values[input_start:input_end])
        Y.append(values[output_start:output_end])
    if not X:
        return np.empty((0, lookback), dtype=values.dtype), np.empty((0, horizon), dtype=values.dtype)
    return np.array(X), np.array(Y)

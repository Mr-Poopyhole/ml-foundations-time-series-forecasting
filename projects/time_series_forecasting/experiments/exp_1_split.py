#读取ETTh1.csv数据集
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("/home/poopyhole/projects/ml-foundations/projects/time_series_forecasting/data/raw/ETTh1.csv")
df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])

#核心参数
LOOKBACK = 168
HORIZON = 24

DATA_LENGTH = len(df)

train_end = int(DATA_LENGTH * 0.7)
val_end = int(DATA_LENGTH * 0.85)
test_end = DATA_LENGTH

#合法窗口
train_starts = range(0, train_end - LOOKBACK - HORIZON + 1)
val_starts = range(train_end - LOOKBACK, val_end - LOOKBACK - HORIZON + 1)
test_starts = range(val_end - LOOKBACK, test_end - LOOKBACK - HORIZON + 1)

#边界检查
assert train_starts[-1] + LOOKBACK + HORIZON <= train_end, "训练集窗口超出范围"
assert val_starts[-1] + LOOKBACK + HORIZON <= val_end, "验证集窗口超出范围"
assert test_starts[-1] + LOOKBACK + HORIZON <= test_end, "测试集窗口超出范围"
assert val_starts[0] + LOOKBACK == train_end, "验证集窗口起点不正确"
assert test_starts[0] + LOOKBACK == val_end, "测试集窗口起点不正确"


import numpy as np

#窗口索引
def get_window_indices(input_start, lookback, horizon):
    """
    获取窗口索引
    :param input_start: 输入窗口起点
    :param lookback: 回溯步数
    :param horizon: 预测步数
    :return: (输入起点，输入终点，输出起点，输出终点) (左闭右开)
    """
    input_end = input_start + lookback
    output_start = input_end
    output_end = output_start + horizon

    return input_start, input_end, output_start, output_end

#滑动窗口数据集构造
def make_windows(values, starts, lookback, horizon):
    """
    根据起点列表生成窗口
    :param values: 数据序列
    :param starts: 起点列表
    :param lookback: 回溯步数
    :param horizon: 预测步数
    :return: (输入窗口, 输出窗口)
    """
    X = []
    y = []
    for start in starts:
        input_start, input_end, output_start, output_end = get_window_indices(start, lookback, horizon)
        X.append(values[input_start:input_end])
        y.append(values[output_start:output_end])

    return np.array(X), np.array(y)

#构造训练集、验证集和测试集
X_train, Y_train = make_windows(df['OT'].values, train_starts, LOOKBACK, HORIZON)
X_val, Y_val = make_windows(df['OT'].values, val_starts, LOOKBACK, HORIZON)
X_test, Y_test = make_windows(df['OT'].values, test_starts, LOOKBACK, HORIZON)

assert X_train.shape == (12003, 168)
assert Y_train.shape == (12003, 24)

assert X_val.shape == (2590, 168)
assert Y_val.shape == (2590, 24)

#补充验证
values = df["OT"].to_numpy()

# 检查第一个训练样本
assert np.array_equal(X_train[0], values[:168])
assert np.array_equal(Y_train[0], values[168:192])

# 检查第一个验证样本
assert np.array_equal(X_val[0], values[12026:12194])
assert np.array_equal(Y_val[0], values[12194:12218])

# 检查输入和目标是否连续
assert X_val[0, -1] == values[12193]
assert Y_val[0, 0] == values[12194]
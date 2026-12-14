import numpy as np
import pytest
from pathlib import Path
from time_series_forecasting.data import load_dataset, get_split_boundaries, get_split_starts, make_windows

DATA_PATH = Path(__file__).parent.parent / "data" / "raw" / "ETTh1.csv"

@pytest.mark.skipif(not DATA_PATH.exists(), reason="ETTh1.csv 不存在，跳过回归测试")

def test_etth1_data_pipeline_regression():
    """回归测试：使用真实 ETTh1 数据验证数据预处理管线"""
    
    # 1. 加载数据
    df = load_dataset(DATA_PATH)
    values = df['OT'].values

    assert len(df) == 17420, f"数据长度不匹配，预期 17420，但得到 {len(df)}"

    
    # 2. 划分边界 
    train_end, val_end, test_end = get_split_boundaries(
        data_length=len(df), 
        train_ratio=0.7, 
        val_ratio=0.15
    )

    assert train_end == 12194, f"训练集结束索引不匹配，预期 12194，但得到 {train_end}"
    assert val_end == 14807, f"验证集结束索引不匹配，预期 14807，但得到 {val_end}"
    assert test_end == 17420, f"测试集结束索引不匹配，预期 17420，但得到 {test_end}"

    # 3. 获取起点
    lookback, horizon = 168, 24
    train_starts, val_starts, test_starts = get_split_starts(
        train_end, val_end, test_end, lookback, horizon
    )

    assert len(train_starts) == 12003, f"训练集起点数量不匹配，预期 {12003}，但得到 {len(train_starts)}"
    assert len(val_starts) == 2590, f"验证集起点数量不匹配，预期 {2590}，但得到 {len(val_starts)}"
    assert len(test_starts) == 2590, f"测试集起点数量不匹配，预期 {2590}，但得到 {len(test_starts)}"

    # 4. 创建窗口
    X_train, Y_train = make_windows(values, train_starts, lookback, horizon)
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)
    X_test, Y_test = make_windows(values, test_starts, lookback, horizon)

    assert X_train.shape == (12003, 168), f"训练集输入形状不匹配，预期 (12003, 168)，但得到 {X_train.shape}"
    assert Y_train.shape == (12003, 24), f"训练集输出形状不匹配，预期 (12003, 24)，但得到 {Y_train.shape}"
    assert X_val.shape == (2590, 168), f"验证集输入形状不匹配，预期 (2590, 168)，但得到 {X_val.shape}"
    assert Y_val.shape == (2590, 24), f"验证集输出形状不匹配，预期 (2590, 24)，但得到 {Y_val.shape}"
    assert X_test.shape == (2590, 168), f"测试集输入形状不匹配，预期 (2590, 168)，但得到 {X_test.shape}"
    assert Y_test.shape == (2590, 24), f"测试集输出形状不匹配，预期 (2590, 24)，但得到 {Y_test.shape}"

    assert np.array_equal(X_train[0], values[0:lookback]), "训练集第一个输入窗口不匹配"
    assert np.array_equal(Y_train[0], values[lookback:lookback + horizon]), "训练集第一个输出窗口不匹配"
    assert np.array_equal(X_train[-1], values[train_end - lookback - horizon:train_end - horizon]), "训练集最后一个输入窗口不匹配"
    assert np.array_equal(Y_train[-1], values[train_end - horizon:train_end]), "训练集最后一个输出窗口不匹配"

    assert np.array_equal(X_val[0], values[train_end - lookback:train_end]), "验证集第一个输入窗口不匹配"
    assert np.array_equal(Y_val[0], values[train_end:train_end + horizon]), "验证集第一个输出窗口不匹配"
    assert np.array_equal(X_val[-1], values[val_end - lookback - horizon:val_end - horizon]), "验证集最后一个输入窗口不匹配"
    assert np.array_equal(Y_val[-1], values[val_end - horizon:val_end]), "验证集最后一个输出窗口不匹配"

    assert np.array_equal(X_test[0], values[val_end - lookback:val_end]), "测试集第一个输入窗口不匹配"
    assert np.array_equal(Y_test[0], values[val_end:val_end + horizon]), "测试集第一个输出窗口不匹配"
    assert np.array_equal(X_test[-1], values[test_end - lookback - horizon:test_end - horizon]), "测试集最后一个输入窗口不匹配"
    assert np.array_equal(Y_test[-1], values[test_end - horizon:test_end]), "测试集最后一个输出窗口不匹配"


    
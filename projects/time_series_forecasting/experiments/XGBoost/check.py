"""
第一轮发现：Absolute 在 Validation 上存在系统性偏差
"""

"""
诊断发现
ETTh1 的 Train、Validation、Test 存在明显的目标变量分布差异。
Absolute XGBoost 在 Validation 上产生显著系统性高估，且 Bias 随预测步长增加。
Test 数据分布部分回归，Absolute 的系统性偏差显著减小。
Delta XGBoost 在 Validation 和 Test 上均保持较小的系统性偏差，说明相对变化建模对目标水平变化具有一定鲁棒性。
Delta 在 Test 上的误差仍然较大，可能与 Test 中真实变化量的波动更大有关。
"""

from pathlib import Path
import numpy as np
from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.persistence import (
    load_predictions
)
from time_series_forecasting.analyze import (
    describe_distribution,
    analyze_prediction_bias,
    analyze_error_decomposition,
)

def main():
    
    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    PREDICTIONS_DIR = CURRENT_DIR.parent.parent / "results" / "predictions"
     
    # --- 实验参数 ---
    lookback = 168
    horizon = 24
    
    # --- 数据准备 ---
    # 加载数据集
    df = load_dataset(DATA_PATH, "date")       
    # 获取数据集划分边界
    train_end, val_end, test_end = get_split_boundaries(len(df))
    # 获取数据集划分起点
    _, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    # 创建验证集和测试集的窗口
    values = df["OT"].to_numpy()
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)
    X_test, Y_test = make_windows(values, test_starts, lookback, horizon)

    # --- 加载数据 ---
    absolute_predictions_val_path = PREDICTIONS_DIR / "Validation" / "xgboost_absolute.npz"
    absolute_predictions_test_path = PREDICTIONS_DIR / "Test" / "xgboost_absolute.npz"
    delta_predictions_val_path = PREDICTIONS_DIR / "Validation" / "xgboost_delta.npz"
    delta_predictions_test_path = PREDICTIONS_DIR / "Test" / "xgboost_delta.npz"
    
    dict_absolute_y_pred_val = load_predictions(absolute_predictions_val_path)
    dict_absolute_y_pred_test = load_predictions(absolute_predictions_test_path)
    dict_delta_y_pred_val = load_predictions(delta_predictions_val_path)
    dict_delta_y_pred_test = load_predictions(delta_predictions_test_path)

    y_pred_absolute_val = dict_absolute_y_pred_val["y_pred"]
    y_pred_delta_val = dict_delta_y_pred_val["y_pred"]
    y_pred_absolute_test = dict_absolute_y_pred_test["y_pred"]
    y_pred_delta_test = dict_delta_y_pred_test["y_pred"]

    """
    假说验证
    """
    #比较OT分布
    describe_distribution(
        "Train OT",
        values[:train_end]
    )

    describe_distribution(
        "Validation OT",
        values[train_end:val_end]
    )

    describe_distribution(
        "Test OT",
        values[val_end:test_end]
    )
    #比较预测分布
    describe_distribution("Absolute Val Prediction", y_pred_absolute_val)
    describe_distribution("Absolute Test Prediction", y_pred_absolute_test)

    describe_distribution("Delta Val Prediction", y_pred_delta_val)
    describe_distribution("Delta Test Prediction", y_pred_delta_test)
    
    #比较anchor预测能力
    anchor_val = X_val[:, -1:]
    anchor_test = X_test[:, -1:]

    describe_distribution("Validation Anchor", anchor_val)
    describe_distribution("Test Anchor", anchor_test)

    describe_distribution(
        "Validation True Delta",
        Y_val - anchor_val
    )

    describe_distribution(
        "Test True Delta",
        Y_test - anchor_test
    )

    """
    预测误差分布
    """

    analyze_prediction_bias(
        Y_val,
        y_pred_absolute_val,
        "Absolute Validation"
    )

    analyze_prediction_bias(
        Y_test,
        y_pred_absolute_test,
        "Absolute Test"
    )

    analyze_prediction_bias(
        Y_val,
        y_pred_delta_val,
        "Delta Validation"
    )

    analyze_prediction_bias(
        Y_test,
        y_pred_delta_test,
        "Delta Test"
    )

    """
    误差分解
    """

    analyze_error_decomposition(
        Y_val,
        y_pred_absolute_val,
        "Absolute Validation"
    )

    analyze_error_decomposition(
        Y_test,
        y_pred_absolute_test,
        "Absolute Test"
    )

    analyze_error_decomposition(
        Y_val,
        y_pred_delta_val,
        "Delta Validation"
    )

    analyze_error_decomposition(
        Y_test,
        y_pred_delta_test,
        "Delta Test"
    )    

    

if __name__ == "__main__":
    main()
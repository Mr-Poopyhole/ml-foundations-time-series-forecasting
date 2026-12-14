from pathlib import Path
import pandas as pd
import numpy as np
from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.preprocessing import(
    make_delta_data,
    inverse_delta_transform,
)
from time_series_forecasting.persistence import (
    load_joblib_model,
)
from time_series_forecasting.analyze import (
    calculate_metrics
)
def main():
    
    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    CHECKPOINT_DIR = CURRENT_DIR.parent.parent / "results" / "checkpoints"
     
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

    # --- 加载模型 ---
    model_xgb_absolute = load_joblib_model(CHECKPOINT_DIR / "xgboost" / "xgboost_absolute.joblib")
    model_xgb_delta = load_joblib_model(CHECKPOINT_DIR / "xgboost" / "xgboost_delta.joblib")

    # 人为控制水平偏移
    shifts = [-15, -10, -5, 0, 5, 10, 15]
    absolute_mae_val_list = []
    delta_mae_val_list = []
    absolute_bias_val_list = []
    delta_bias_val_list = []
    
    records_val = []

    for shift in shifts:
        
        X_val_shifted = X_val + shift
        Y_val_shifted = Y_val + shift

        # 使用absolute模型进行预测
        y_pred_absolute_val = model_xgb_absolute.predict(X_val_shifted)

        # 计算absolute预测的指标
        absolute_metrics_val = calculate_metrics(Y_val_shifted, y_pred_absolute_val)
        absolute_mae_val_list.append(absolute_metrics_val["mae"])
        absolute_bias_val_list.append(absolute_metrics_val["bias"])

        # 使用delta模型进行预测
        X_val_delta, _ , anchor_val = make_delta_data(X_val_shifted, Y_val_shifted)
        y_pred_delta_val = model_xgb_delta.predict(X_val_delta)
        y_pred_delta_val = inverse_delta_transform(y_pred_delta_val, anchor_val)

        # 计算delta预测的指标
        delta_metrics_val = calculate_metrics(Y_val_shifted, y_pred_delta_val)
        delta_mae_val_list.append(delta_metrics_val["mae"])
        delta_bias_val_list.append(delta_metrics_val["bias"])
        
        
        # 记录验证集结果
        records_val.append({
            "shift": shift,
            "absolute_mae": absolute_metrics_val["mae"],
            "absolute_rmse": absolute_metrics_val["rmse"],
            "absolute_bias": absolute_metrics_val["bias"],
            "delta_mae": delta_metrics_val["mae"],
            "delta_rmse": delta_metrics_val["rmse"],
            "delta_bias": delta_metrics_val["bias"],
        })
    
    # 输出验证集结果
    val_results = pd.DataFrame(records_val)
    print(val_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 绘制 Shift 对 MAE 和 Bias 的影响图
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(shifts, absolute_mae_val_list, label="Absolute")
    plt.plot(shifts, delta_mae_val_list, label="Delta")
    plt.xlabel("Shift")
    plt.ylabel("MAE")
    plt.title("Impact of Level Shift on MAE")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(shifts, absolute_bias_val_list, label="Absolute")
    plt.plot(shifts, delta_bias_val_list, label="Delta")
    plt.xlabel("Shift")
    plt.ylabel("Bias")
    plt.title("Impact of Level Shift on Bias")
    plt.legend()

    plt.show()

if __name__ == "__main__":
    main()
from time_series_forecasting.persistence import load_joblib_model,save_predictions
from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.metrics import (
    mae_rmse_evaluation,
    mae_rmse_by_horizon_evaluation,
)
from pathlib import Path
import numpy as np

def main():
    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    CHECKPOINT_DIR = CURRENT_DIR.parent.parent / "results" / "checkpoints"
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

    # --- 加载模型 ---
    model_lr = load_joblib_model(CHECKPOINT_DIR / "linear_regression.joblib")

    # --- 计算验证集和测试集的 MAE 和 RMSE ---
    val_mae, val_rmse = mae_rmse_evaluation(Y_val, model_lr.predict(X_val))
    test_mae, test_rmse = mae_rmse_evaluation(Y_test, model_lr.predict(X_test))

    print(f"Validation Set - Linear Regression: MAE = {val_mae:.4f}, RMSE = {val_rmse:.4f}")
    print(f"Test Set - Linear Regression: MAE = {test_mae:.4f}, RMSE = {test_rmse:.4f}")

    # --- 计算验证集和测试集的 MAE 和 RMSE 按时间步长 ---
    val_mae_by_horizon, val_rmse_by_horizon = mae_rmse_by_horizon_evaluation(Y_val, model_lr.predict(X_val))
    test_mae_by_horizon, test_rmse_by_horizon = mae_rmse_by_horizon_evaluation(Y_test, model_lr.predict(X_test))

    print(f"Validation Set - Linear Regression by Horizon: MAE = {val_mae_by_horizon}, RMSE = {val_rmse_by_horizon}")
    print(f"Test Set - Linear Regression by Horizon: MAE = {test_mae_by_horizon}, RMSE = {test_rmse_by_horizon}")

    # --- 保存验证集和测试集的预测结果 ---
    save_predictions(Y_val, model_lr.predict(X_val), np.array(list(val_starts)), PREDICTIONS_DIR / "Validation" / "linear_regression.npz")
    save_predictions(Y_test, model_lr.predict(X_test), np.array(list(test_starts)), PREDICTIONS_DIR / "Test" / "linear_regression.npz")

if __name__ == "__main__":
    main()
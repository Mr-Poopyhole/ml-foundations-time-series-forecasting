from time_series_forecasting.models.baselines import predict_last_value, predict_seasonal_naive
from time_series_forecasting.metrics import mae_rmse_evaluation, mae_rmse_by_horizon_evaluation
from time_series_forecasting.data import load_dataset, get_split_boundaries, get_split_starts, make_windows
from time_series_forecasting.persistence import save_predictions
from pathlib import Path
import numpy as np

def main():
    # --- 设置路径 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    PREDICTIONS_VAL_LV_PATH = CURRENT_DIR.parent.parent / "results" / "predictions" / "Validation"/"baselines_lastvalue.npz"
    PREDICTIONS_VAL_SN_PATH = CURRENT_DIR.parent.parent / "results" / "predictions" / "Validation"/"baselines_seasonalnaive.npz"
    PREDICTIONS_TEST_LV_PATH = CURRENT_DIR.parent.parent / "results" / "predictions" / "Test"/"baselines_lastvalue.npz"
    PREDICTIONS_TEST_SN_PATH = CURRENT_DIR.parent.parent / "results" / "predictions" / "Test"/"baselines_seasonalnaive.npz"
    # --- 实验参数 ---
    lookback = 168
    horizon = 24

    # --- 数据准备 ---
    # 加载数据集
    df = load_dataset(DATA_PATH, "date")       
    # 获取数据集划分边界
    train_end, val_end, test_end = get_split_boundaries(len(df))
    # 获取数据集划分起点
    _ , val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    # 创建验证集和测试集的窗口
    values = df["OT"].to_numpy()
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)
    X_test, Y_test = make_windows(values, test_starts, lookback, horizon)

    # --- 使用 Last Value Baseline 进行预测 ---
    Y_val_pred_lv = predict_last_value(X_val, horizon)
    Y_test_pred_lv = predict_last_value(X_test, horizon)

    # --- 使用 Seasonal Naive Baseline 进行预测 ---
    Y_val_pred_sn = predict_seasonal_naive(X_val, horizon, season_length=24)
    Y_test_pred_sn = predict_seasonal_naive(X_test, horizon,season_length=24)

    # --- 计算验证集和测试集的 MAE 和 RMSE ---
    mae_val_lv, rmse_val_lv = mae_rmse_evaluation(Y_val, Y_val_pred_lv)
    mae_val_sn, rmse_val_sn = mae_rmse_evaluation(Y_val, Y_val_pred_sn)
    mae_test_lv, rmse_test_lv = mae_rmse_evaluation(Y_test, Y_test_pred_lv)
    mae_test_sn, rmse_test_sn = mae_rmse_evaluation(Y_test, Y_test_pred_sn)

    print(f"Validation Set - Last Value Baseline: MAE = {mae_val_lv:.4f}, RMSE = {rmse_val_lv:.4f}")
    print(f"Validation Set - Seasonal Naive Baseline: MAE = {mae_val_sn:.4f}, RMSE = {rmse_val_sn:.4f}")
    print(f"Test Set - Last Value Baseline: MAE = {mae_test_lv:.4f}, RMSE = {rmse_test_lv:.4f}")
    print(f"Test Set - Seasonal Naive Baseline: MAE = {mae_test_sn:.4f}, RMSE = {rmse_test_sn:.4f}")

    # --- 计算验证集和测试集的 MAE 和 RMSE 按时间步长 ---
    mae_by_horizon_val_lv, rmse_by_horizon_val_lv = mae_rmse_by_horizon_evaluation(Y_val, Y_val_pred_lv)
    mae_by_horizon_val_sn, rmse_by_horizon_val_sn = mae_rmse_by_horizon_evaluation(Y_val, Y_val_pred_sn)
    mae_by_horizon_test_lv, rmse_by_horizon_test_lv = mae_rmse_by_horizon_evaluation(Y_test, Y_test_pred_lv)
    mae_by_horizon_test_sn, rmse_by_horizon_test_sn = mae_rmse_by_horizon_evaluation(Y_test, Y_test_pred_sn)

    print(f"Validation Set - Last Value Baseline by Horizon: MAE = {mae_by_horizon_val_lv}, RMSE = {rmse_by_horizon_val_lv}")
    print(f"Validation Set - Seasonal Naive Baseline by Horizon: MAE = {mae_by_horizon_val_sn}, RMSE = {rmse_by_horizon_val_sn}")
    print(f"Test Set - Last Value Baseline by Horizon: MAE = {mae_by_horizon_test_lv}, RMSE = {rmse_by_horizon_test_lv}")
    print(f"Test Set - Seasonal Naive Baseline by Horizon: MAE = {mae_by_horizon_test_sn}, RMSE = {rmse_by_horizon_test_sn}")

    # --- 保存预测结果 ---
    save_predictions(Y_val, Y_val_pred_lv, np.array(list(val_starts)), PREDICTIONS_VAL_LV_PATH)
    save_predictions(Y_val, Y_val_pred_sn, np.array(list(val_starts)), PREDICTIONS_VAL_SN_PATH)
    save_predictions(Y_test, Y_test_pred_lv, np.array(list(test_starts)), PREDICTIONS_TEST_LV_PATH)
    save_predictions(Y_test, Y_test_pred_sn, np.array(list(test_starts)), PREDICTIONS_TEST_SN_PATH)

if __name__ == "__main__":
    main()
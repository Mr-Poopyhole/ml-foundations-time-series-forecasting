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
from time_series_forecasting.preprocessing import (
    inverse_delta_transform,
    make_delta_data,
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
    model_xgb_absolute = load_joblib_model(CHECKPOINT_DIR / "xgboost" / "xgboost_absolute.joblib")
    model_xgb_delta = load_joblib_model(CHECKPOINT_DIR / "xgboost" / "xgboost_delta.joblib")

    # --- XGBoost_absolute预测 ---
    y_pred_absolute_val = model_xgb_absolute.predict(X_val)
    y_pred_absolute_test = model_xgb_absolute.predict(X_test)
    
    # --- XGBoost_delta预测与转化 ---
    X_val_delta, _ , anchor_val = make_delta_data(X_val, Y_val)
    X_test_delta, _ , anchor_test = make_delta_data(X_test, Y_test)
    y_pred_delta_val = model_xgb_delta.predict(X_val_delta)
    y_pred_delta_test = model_xgb_delta.predict(X_test_delta)
    y_pred_delta_val = inverse_delta_transform(y_pred_delta_val, anchor_val)
    y_pred_delta_test = inverse_delta_transform(y_pred_delta_test, anchor_test)

    # --- 计算指标 ---
    mae_absolute_val, rmse_absolute_val = mae_rmse_evaluation(Y_val, y_pred_absolute_val)
    mae_absolute_test, rmse_absolute_test = mae_rmse_evaluation(Y_test, y_pred_absolute_test)
    mae_delta_val, rmse_delta_val = mae_rmse_evaluation(Y_val, y_pred_delta_val)
    mae_delta_test, rmse_delta_test = mae_rmse_evaluation(Y_test, y_pred_delta_test)

    print("XGBoost Absolute - Validation MAE:", mae_absolute_val, "RMSE:", rmse_absolute_val)
    print("XGBoost Absolute - Test MAE:", mae_absolute_test, "RMSE:", rmse_absolute_test)
    print("XGBoost Delta - Validation MAE:", mae_delta_val, "RMSE:", rmse_delta_val)
    print("XGBoost Delta - Test MAE:", mae_delta_test, "RMSE:", rmse_delta_test)

    # --- 计算每步预测的指标 ---
    mae_by_horizon_absolute_val, rmse_by_horizon_absolute_val = mae_rmse_by_horizon_evaluation(Y_val, y_pred_absolute_val)
    mae_by_horizon_absolute_test, rmse_by_horizon_absolute_test = mae_rmse_by_horizon_evaluation(Y_test, y_pred_absolute_test)
    mae_by_horizon_delta_val, rmse_by_horizon_delta_val = mae_rmse_by_horizon_evaluation(Y_val, y_pred_delta_val)
    mae_by_horizon_delta_test, rmse_by_horizon_delta_test = mae_rmse_by_horizon_evaluation(Y_test, y_pred_delta_test)

    print("XGBoost Absolute - Validation MAE by Horizon:", mae_by_horizon_absolute_val)
    print("XGBoost Absolute - Validation RMSE by Horizon:", rmse_by_horizon_absolute_val)
    print("XGBoost Absolute - Test MAE by Horizon:", mae_by_horizon_absolute_test)
    print("XGBoost Absolute - Test RMSE by Horizon:", rmse_by_horizon_absolute_test)

    print("XGBoost Delta - Validation MAE by Horizon:", mae_by_horizon_delta_val)
    print("XGBoost Delta - Validation RMSE by Horizon:", rmse_by_horizon_delta_val)
    print("XGBoost Delta - Test MAE by Horizon:", mae_by_horizon_delta_test)
    print("XGBoost Delta - Test RMSE by Horizon:", rmse_by_horizon_delta_test)

    # --- 保存预测结果 ---
    save_predictions(Y_val, y_pred_absolute_val, np.array(list(val_starts)),PREDICTIONS_DIR / "Validation" / "xgboost_absolute.npz")
    save_predictions(Y_test, y_pred_absolute_test, np.array(list(test_starts)), PREDICTIONS_DIR / "Test" / "xgboost_absolute.npz")
    save_predictions(Y_val, y_pred_delta_val, np.array(list(val_starts)), PREDICTIONS_DIR / "Validation" / "xgboost_delta.npz")
    save_predictions(Y_test, y_pred_delta_test, np.array(list(test_starts)), PREDICTIONS_DIR / "Test" / "xgboost_delta.npz")


if __name__ == "__main__":
    main()

"""
有意思的现象，delta模型在val上有显著优势，但在test上没有，可验证分布漂移假说
"""

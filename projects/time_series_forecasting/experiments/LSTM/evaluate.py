from pathlib import Path
import torch
import numpy as np
from time_series_forecasting.models.lstm import LSTMForecaster
from time_series_forecasting.persistence import load_torch_checkpoint, load_joblib_model, save_predictions
from time_series_forecasting.preprocessing import inverse_standard_scaler_transform
from time_series_forecasting.metrics import mae_rmse_evaluation, mae_rmse_by_horizon_evaluation
from dataloader import prepare_dataloaders

def main():
    #--- 设置设备 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 路径设置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    SCALER_PATH = CURRENT_DIR.parent.parent / "results" / "checkpoints" / "lstm" / "lstm_scaler.joblib"
    CHECKPOINT_PATH = CURRENT_DIR.parent.parent / "results" / "checkpoints" / "lstm" / "lstm_best.pt"
    PREDICTIONS_VAL_PATH = CURRENT_DIR.parent.parent / "results" / "predictions" /"Validation"/ "lstm.npz"
    PREDICTIONS_TEST_PATH = CURRENT_DIR.parent.parent / "results" / "predictions" /"Test"/ "lstm.npz"
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    
    # --- 加载checkpoints和标准化器 ---
    checkpoint = load_torch_checkpoint(
        CHECKPOINT_PATH,
        map_location=device
    )
    model_config = checkpoint["model_config"]
    scaler = load_joblib_model(SCALER_PATH)
    _, val_loader, test_loader, scaler, val_starts, test_starts = prepare_dataloaders(
        data_path=DATA_PATH,
        lookback=168,
        horizon=24,
        batch_size=64,
        seed=42,
        scaler=scaler,
    )
    
    # --- 重建模型 ---
    restored_model = LSTMForecaster(
        **model_config
    ).to(device)
    restored_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )
    restored_model.eval()

    # --- 验证集检查 ---
    targets = []
    predictions = []
    val_loss_sum = 0.0
    criterion = torch.nn.MSELoss()
    with torch.inference_mode():
        for x_val, y_val in val_loader:
            x_val = x_val.to(device)
            y_val = y_val.to(device)

            targets.append(y_val.cpu().numpy())
            y_pred = restored_model(x_val)         
            predictions.append(y_pred.cpu().numpy())
            loss = criterion(y_pred, y_val)
            val_loss_sum += loss.item() * x_val.size(0)

    # --- 计算恢复的验证损失 ---
    restored_val_loss = val_loss_sum / len(val_loader.dataset)
    print("Checkpoint Best Loss:", checkpoint["best_val_loss"])
    print("Restored Validation Loss:", restored_val_loss)
    assert np.isclose(restored_val_loss, checkpoint["best_val_loss"], rtol=1e-5), "恢复的验证损失与检查点的最佳验证损失不匹配"
    print("验证集检查通过。")

    # --- 反标准化预测和目标 ---
    y_true = inverse_standard_scaler_transform(np.concatenate(targets, axis=0), scaler=scaler)
    y_pred = inverse_standard_scaler_transform(np.concatenate(predictions, axis=0), scaler=scaler)

    # --- 计算 MAE 和 RMSE ---
    mae, rmse = mae_rmse_evaluation(y_true, y_pred)
    print("Validation MAE:", mae)
    print("Validation RMSE:", rmse)

    # --- 计算按预测步长的 MAE 和 RMSE ---
    mae_by_horizon, rmse_by_horizon = mae_rmse_by_horizon_evaluation(y_true, y_pred)
    print("Validation MAE by Horizon: ", mae_by_horizon)
    print("Validation RMSE by Horizon: ", rmse_by_horizon)

    # --- 保存预测结果 ---
    save_predictions(y_true=y_true, y_pred=y_pred, starts=val_starts, path=PREDICTIONS_VAL_PATH)



    # --- 测试集评估 ---
    test_loss_sum = 0.0
    predictions = []
    targets = []
    with torch.inference_mode():
        for x_test, y_test in test_loader:
            x_test = x_test.to(device)
            y_test = y_test.to(device)
            
            targets.append(y_test.cpu().numpy())
            
            y_pred = restored_model(x_test)
            predictions.append(y_pred.cpu().numpy())
            
            loss = criterion(y_pred, y_test)
            test_loss_sum += loss.item() * x_test.size(0)

    # --- 计算测试损失 ---
    test_loss = test_loss_sum / len(test_loader.dataset)
    print("Test Loss(Standardized):", test_loss)

    # --- 反标准化预测和目标 ---
    y_true = inverse_standard_scaler_transform(np.concatenate(targets, axis=0), scaler=scaler)
    y_pred = inverse_standard_scaler_transform(np.concatenate(predictions, axis=0), scaler=scaler)

    # --- 计算 MAE 和 RMSE ---
    mae, rmse = mae_rmse_evaluation(y_true, y_pred)
    print("MAE:", mae)
    print("RMSE:", rmse)

    # --- 计算按预测步长的 MAE 和 RMSE ---
    mae_by_horizon, rmse_by_horizon = mae_rmse_by_horizon_evaluation(y_true, y_pred)
    print("MAE by Horizon: ", mae_by_horizon)
    print("RMSE by Horizon: ", rmse_by_horizon)

    # --- 保存预测结果 ---
    save_predictions(y_true=y_true, y_pred=y_pred, starts=test_starts, path=PREDICTIONS_TEST_PATH)

if __name__ == "__main__":
    main()


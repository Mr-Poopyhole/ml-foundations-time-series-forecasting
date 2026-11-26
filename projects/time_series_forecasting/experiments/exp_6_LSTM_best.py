from exp_6_LSTM_base import model_lstm, val_loader, device, CHECKPOINT_PATH, best_val_loss
from exp_1_split import Y_val
from exp_5_dataloader import scaler
import torch
import numpy as np
#恢复最佳模型
model_lstm.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device)["model_state_dict"])

# 切换到评估模式
model_lstm.eval() 

#收集完整验证集预测
predictions = []
targets = []
with torch.no_grad():
    for x_val, y_val in val_loader:
        x_val, y_val = x_val.to(device), y_val.to(device)
        y_val_pred = model_lstm(x_val)
        predictions.append(y_val_pred.cpu().numpy())
        targets.append(y_val.cpu().numpy())

pred_lstm_scaled = np.concatenate(predictions, axis=0)
target_lstm_scaled = np.concatenate(targets, axis=0)

print("pred_lstm_scaled shape:", pred_lstm_scaled.shape)
print("target_lstm_scaled shape:", target_lstm_scaled.shape)

def inverse_transform(scaled_data, scaler):
    """
    将缩放后的数据反向转换为原始尺度
    :param scaled_data: 缩放后的数据 (num_samples, HORIZON)
    :param scaler: 用于缩放的scaler对象
    :return: 原始尺度的数据 (num_samples, HORIZON)
    """
    # 检查输入数据的形状
    if len(scaled_data.shape) != 2:
        raise ValueError("scaled_data必须是二维数组，形状为(num_samples, HORIZON)")

    # 使用scaler的inverse_transform方法进行反向转换
    original_data = scaler.inverse_transform(scaled_data)

    return original_data

pred_lstm_original = inverse_transform(pred_lstm_scaled, scaler)
target_lstm_original = inverse_transform(target_lstm_scaled, scaler)

#检查
# 检查恢复后的真实目标是否与原始 Y_val 一致
assert np.allclose(
    target_lstm_original,
    Y_val,
    atol=1e-5
)

# 检查恢复后的模型损失
restored_mse = np.mean(
    (pred_lstm_original - target_lstm_original) ** 2
)
restored_rmse = np.sqrt(restored_mse)

print("Restored Validation MSE:", restored_mse)

assert np.isclose(
    restored_mse,
    best_val_loss,
    atol=1e-6
)
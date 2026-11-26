from exp_1_split import LOOKBACK, HORIZON, Y_val, X_val

import numpy as np

#LastValue基准
def predict_last_value(X, HORIZON):
    """
    LastValue基准预测
    :param X: 输入窗口
    :param HORIZON: 预测步数
    :return: 预测值
    """
    last_value = X[:, -1:]  # 获取输入窗口的最后一个值
    return np.repeat(last_value, HORIZON, axis=1)  # 重复最后一个值HORIZON次作为预测值
    

#SeasonalNaive基准
def predict_seasonal_naive(X, HORIZON, season_length = 24):
    """
    SeasonalNaive基准预测
    :param X: 输入窗口
    :param HORIZON: 预测步数
    :param season_length: 季节长度
    :return: 预测值
    """
    # 获取输入窗口的最后一个季节的值
    last_season = X[:, -season_length:]  # 获取输入窗口的最后一个季节的值
    # 重复最后一个季节的值以匹配预测步数
    repeats = HORIZON // season_length + 1  # 计算需要重复的次数，后面会截取前HORIZON个值
    seasonal_values = np.tile(last_season, (1, repeats))[:, :HORIZON]  # 重复并截取前HORIZON个值
    return seasonal_values


#参考标准MAE与RMSE
def evaluate_predictions(y_true, y_pred):
    """
    评估预测结果
    :param y_true: 真实值
    :param y_pred: 预测值
    :return: MAE, RMSE
    """
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return mae, rmse

mae_lv, rmse_lv = evaluate_predictions(Y_val, predict_last_value(X_val, HORIZON))
mae_sn, rmse_sn = evaluate_predictions(Y_val, predict_seasonal_naive(X_val, HORIZON))

print(f"LastValue基准: MAE={mae_lv:.4f}, RMSE={rmse_lv:.4f}")
print(f"SeasonalNaive基准: MAE={mae_sn:.4f}, RMSE={rmse_sn:.4f}")

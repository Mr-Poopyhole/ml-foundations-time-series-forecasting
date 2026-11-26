from exp_1_split import LOOKBACK, HORIZON, Y_val, X_val
from exp_2_baseline import predict_last_value
from exp_3_LinearRegerssion import model_lr
from exp_4_XGBoost_delta import model_xgb_delta
from exp_6_LSTM_best import model_lstm
import numpy as np
def mae_by_horizon(y_true, y_pred):
    """
    按预测步数计算MAE
    :param y_true: 真实值 (num_samples, HORIZON)
    :param y_pred: 预测值 (num_samples, HORIZON)
    :return: 每个预测步数的MAE
    """
    mae_per_horizon = np.mean(np.abs(y_true - y_pred), axis=0)
    return mae_per_horizon

#计算LastValue、LinearRegression和XGBoost Delta模型在验证集上的每步MAE
mae_lv_per_horizon = mae_by_horizon(Y_val, predict_last_value(X_val, HORIZON))
mae_lr_per_horizon = mae_by_horizon(Y_val, model_lr.predict(X_val))
mae_xgb_delta_per_horizon = mae_by_horizon(Y_val, model_xgb_delta.predict(X_val))
mae_lstm_per_horizon = mae_by_horizon(Y_val, model_lstm.predict(X_val))
#输出验证集的MAE
print("LastValue MAE per horizon:", mae_lv_per_horizon)
print("Linear Regression MAE per horizon:", mae_lr_per_horizon)
print("XGBoost Delta Model MAE per horizon:", mae_xgb_delta_per_horizon)
print("LSTM Model MAE per horizon:", mae_lstm_per_horizon)
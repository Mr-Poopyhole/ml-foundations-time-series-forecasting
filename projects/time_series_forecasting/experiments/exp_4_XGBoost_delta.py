from exp_1_split import LOOKBACK, HORIZON, Y_val, X_val, X_train, Y_train, train_end, val_end, df
from exp_2_baseline import evaluate_predictions
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

#Delta数据集构造
def make_delta_data(X, Y):
    """
    生成增量数据集
    :param X: 输入窗口
    :param Y: 输出窗口
    :return: 增量数据集 (X_delta, Y_delta) 和anchor值
    """
    # 计算输入窗口的最后一个值
    last_input = X[:, -1:]  # shape: (num_samples, 1)

    # 计算输入窗口相对于最后一个输入值的增量
    X_delta = X - last_input  # shape: (num_samples, LOOKBACK)
    
    # 计算输出窗口相对于最后一个输入值的增量
    Y_delta = Y - last_input  # shape: (num_samples, HORIZON)
    
    return X_delta, Y_delta, last_input

print("X_train shape:", X_train.shape)
X_train_delta, Y_train_delta, anchor_train = make_delta_data(X_train, Y_train)
print("X_train_delta shape:", X_train_delta.shape)
print("Y_train_delta shape:", Y_train_delta.shape)
print("Anchor_train shape:", anchor_train.shape)

assert X_train_delta.shape == (len(X_train), LOOKBACK)
assert Y_train_delta.shape == (len(Y_train), HORIZON)

print("X_val shape:", X_val.shape)
X_val_delta, Y_val_delta, anchor_val = make_delta_data(X_val, Y_val)
print("X_val_delta shape:", X_val_delta.shape)
print("Y_val_delta shape:", Y_val_delta.shape)
print("Anchor_val shape:", anchor_val.shape)

assert X_val_delta.shape == (len(X_val), LOOKBACK)
assert Y_val_delta.shape == (len(Y_val), HORIZON)



model_xgb_delta = MultiOutputRegressor(
    XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2
    ),
    n_jobs=1
)

#使用delta数据集训练模型
model_xgb_delta.fit(X_train_delta, Y_train_delta)

#预测val的delta
Y_val_delta_pred = model_xgb_delta.predict(X_val_delta)

#加回anchor值得到最终预测
Y_val_pred = Y_val_delta_pred + anchor_val

#分别计算train/val的MAE和RMSE
mae_train, rmse_train = evaluate_predictions(Y_train, model_xgb_delta.predict(X_train_delta) + anchor_train)
print(f"Delta Model Train: MAE={mae_train:.4f}, RMSE={rmse_train:.4f}")

mae, rmse = evaluate_predictions(Y_val, Y_val_pred)
print(f"Delta Model Val: MAE={mae:.4f}, RMSE={rmse:.4f}")
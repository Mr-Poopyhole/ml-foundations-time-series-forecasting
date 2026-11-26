from exp_1_split import LOOKBACK, HORIZON, Y_val, X_val, X_train, Y_train, train_end, val_end, df
from exp_2_baseline import evaluate_predictions
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

base_model = XGBRegressor(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=2
)

model_xgb = MultiOutputRegressor(base_model, n_jobs=1)

#1：使用 X_train、Y_train 训练
model_xgb.fit(X_train, Y_train)

#2：预测 X_val
y_pred = model_xgb.predict(X_val)

#3：检查预测结果 shape
print(f"Prediction shape: {y_pred.shape}")

#4：计算 Validation MAE、RMSE
mae, rmse = evaluate_predictions(Y_val, y_pred)
print(f"XGBoost Model: MAE={mae:.4f}, RMSE={rmse:.4f}")

"""
诊断
"""

#比较train和val的MAE和RMSE
y_train_pred = model_xgb.predict(X_train)
mae_train, rmse_train = evaluate_predictions(Y_train, y_train_pred)
print(f"Train MAE={mae_train:.4f}, RMSE={rmse_train:.4f}")
print(f"Validation MAE={mae:.4f}, RMSE={rmse:.4f}")

#比较目标值范围
train_ot = df["OT"].iloc[:train_end]
val_ot = df["OT"].iloc[train_end:val_end]

print("Train:", train_ot.min(), train_ot.max())
print("Val:", val_ot.min(), val_ot.max())

print("Val prediction range:",
      y_pred.min(), y_pred.max())


"""
采用Delta
"""



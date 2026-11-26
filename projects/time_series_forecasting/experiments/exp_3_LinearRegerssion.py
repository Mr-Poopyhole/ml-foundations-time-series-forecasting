from exp_1_split import LOOKBACK, HORIZON, X_train, Y_train, X_val, Y_val
from exp_2_baseline import evaluate_predictions
from sklearn.linear_model import LinearRegression
import numpy as np

model_lr = LinearRegression()

#训练集上拟合模型
model_lr.fit(X_train, Y_train)

#验证集上预测24步
y_pred = model_lr.predict(X_val)

#使用evaluate_predictions函数评估预测结果
mae, rmse = evaluate_predictions(Y_val, y_pred)
print(f"Linear Regression Model: MAE={mae:.4f}, RMSE={rmse:.4f}")

"""
import matplotlib.pyplot as plt
import seaborn as sns

coef = model.coef_

plt.figure(figsize=(14, 6))

sns.heatmap(coef, annot=True, fmt=".2f", cmap="coolwarm", center=0, cbar_kws={'label': 'Coefficient Value'})

plt.xlabel("Historical Lag")
plt.ylabel("Forecast Horizon")
plt.title("Linear Regression Coefficients")
plt.show()

from sklearn.linear_model import LinearRegression

#模型a采用完整训练集
model_a = LinearRegression()
model_a.fit(X_train, Y_train)

#模型b采用前90%的训练集
model_b = LinearRegression()
model_b.fit(X_train[:int(0.9 * len(X_train))], Y_train[:int(0.9 * len(Y_train))])

coef_a = model_a.coef_[0]
coef_b = model_b.coef_[0]

#计算两组系数之间的L2距离和相对差异
l2_distance = np.linalg.norm(coef_a - coef_b)
l2_distance_relative = l2_distance / np.linalg.norm(coef_a)
print(f"L2距离: {l2_distance:.4f}")
print(f"相对差异: {l2_distance_relative:.4f}")

# 评估两个模型在验证集上的表现
pred_a = model_a.predict(X_val)
pred_b = model_b.predict(X_val)

mae_a, rmse_a = evaluate_predictions(Y_val, pred_a)
mae_b, rmse_b = evaluate_predictions(Y_val, pred_b)

print(f"Model A: MAE={mae_a:.4f}, RMSE={rmse_a:.4f}")
print(f"Model B: MAE={mae_b:.4f}, RMSE={rmse_b:.4f}")

from sklearn.linear_model import Ridge

#比较不同强度下的岭回归模型
alphas = [1e3, 1e4, 1e5, 1e6]

for alpha in alphas:
    model = Ridge(alpha=alpha)

    model.fit(X_train, Y_train)

    pred = model.predict(X_val)

    mae, rmse = evaluate_predictions(Y_val, pred)

    l2_norm = np.linalg.norm(model.coef_)
    print(f"Alpha: {alpha}, MAE: {mae:.4f}, RMSE: {rmse:.4f}, L2 Norm: {l2_norm:.4f}")

"""
from pathlib import Path
import numpy as np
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
from time_series_forecasting.persistence import (
    load_joblib_model,
)


RIDGE_ALPHAS = (
    0.1, 1, 10, 100,
    1000, 10000, 100000, 1000000,
)


def evaluate_model(
    name,
    model,
    X_train,
    Y_train,
    X_val,
    Y_val,
):
    # --- 预测 ---
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    # --- 整体指标 ---
    train_mae, train_rmse = mae_rmse_evaluation(
        Y_train, train_pred
    )

    val_mae, val_rmse = mae_rmse_evaluation(
        Y_val, val_pred
    )

    print(f"\n========== {name} ==========")
    print(f"Train MAE:  {train_mae:.6f}")
    print(f"Train RMSE: {train_rmse:.6f}")
    print(f"Val MAE:    {val_mae:.6f}")
    print(f"Val RMSE:   {val_rmse:.6f}")

    # --- 按预测步长评估 ---
    mae_h, rmse_h = mae_rmse_by_horizon_evaluation(
        Y_val, val_pred
    )

    print("Val MAE by Horizon:")
    print(np.round(mae_h, 4))

    print("Val RMSE by Horizon:")
    print(np.round(rmse_h, 4))

    return val_mae, val_rmse


def main():
    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent

    DATA_PATH = (
        CURRENT_DIR.parent.parent
        / "data" / "raw" / "ETTh1.csv"
    )

    CHECKPOINT_DIR = (
        CURRENT_DIR.parent.parent
        / "results" / "checkpoints"
    )

    # --- 实验参数 ---
    lookback = 168
    horizon = 24

    # --- 数据准备 ---
    df = load_dataset(DATA_PATH, "date")
    values = df["OT"].to_numpy()

    train_end, val_end, test_end = get_split_boundaries(
        len(df)
    )

    train_starts, val_starts, _ = get_split_starts(
        train_end,
        val_end,
        test_end,
        lookback,
        horizon,
    )

    X_train, Y_train = make_windows(
        values, train_starts, lookback, horizon
    )

    X_val, Y_val = make_windows(
        values, val_starts, lookback, horizon
    )

    val_starts = np.asarray(list(val_starts))

    # --- 加载并评估模型 ---
    results = []

    # Linear Regression
    model_lr = load_joblib_model(
        CHECKPOINT_DIR / "linear_regression.joblib"
    )

    metrics = evaluate_model(
        "LinearRegression",
        model_lr,
        X_train, Y_train,
        X_val, Y_val,
    )

    results.append(("LinearRegression", *metrics))

    # Ridge Regression
    for alpha in RIDGE_ALPHAS:

        model = load_joblib_model(
            CHECKPOINT_DIR
            / "ridge_regression"
            / f"ridge_alpha_{alpha:g}.joblib"
        )

        metrics = evaluate_model(
            f"Ridge alpha={alpha:g}",
            model,
            X_train, Y_train,
            X_val, Y_val,
        )

        results.append((f"Ridge alpha={alpha:g}", *metrics))

    # --- 按 Validation MAE 排序 ---
    results.sort(key=lambda x: x[1])

    print("\n========== Validation MAE Ranking ==========")

    for name, mae, rmse in results:
        print(
            f"{name:<25} "
            f"MAE={mae:.6f} "
            f"RMSE={rmse:.6f}"
        )


if __name__ == "__main__":
    main()

"""
结果显示正则化几乎没有效果，
我们这里最后只选择了线性回归模型作为最终的模型。
"""
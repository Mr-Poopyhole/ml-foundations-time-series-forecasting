from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge
from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.persistence import save_joblib_model


def main():
    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    CHECKPOINT_DIR = (
        CURRENT_DIR.parent.parent / "results" / "checkpoints"
    )

    # --- 实验参数 ---
    lookback = 168
    horizon = 24

    # --- 数据准备 ---
    df = load_dataset(DATA_PATH, "date")
    values = df["OT"].to_numpy()

    train_end, val_end, test_end = get_split_boundaries(len(df))

    train_starts, _, _ = get_split_starts(
        train_end, val_end, test_end, lookback, horizon
    )

    X_train, Y_train = make_windows(
        values, train_starts, lookback, horizon
    )

    # --- 线性回归模型训练 ---
    model_lr = LinearRegression()
    model_lr.fit(X_train, Y_train)

    save_joblib_model(
        model_lr,
        CHECKPOINT_DIR / "linear_regression.joblib",
    )

    print("Linear Regression 训练完成。")

    # --- 岭回归模型训练 ---
    ridge_alphas = [
        0.1,1,10,100,1000,10000,100000,1000000,
    ]

    for alpha in ridge_alphas:
        ridge_model = Ridge(alpha=alpha)
        ridge_model.fit(X_train, Y_train)

        save_joblib_model(
            ridge_model,
            CHECKPOINT_DIR / "ridge_regression" /f"ridge_alpha_{alpha:g}.joblib",
        )

        print(f"Ridge alpha={alpha} 训练完成。")


if __name__ == "__main__":
    main()

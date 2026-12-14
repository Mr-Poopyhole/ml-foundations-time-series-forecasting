from pathlib import Path

from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.preprocessing import make_delta_data
from time_series_forecasting.persistence import save_joblib_model


# --- XGBoost 配置 ---
XGB_CONFIG = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
    "objective": "reg:squarederror",
    "random_state": 42,
    "n_jobs": 2,
}


def build_xgb_model():
    """
    构建多输出 XGBoost 模型。

    MultiOutputRegressor 会为每个预测步独立训练一个模型。
    """
    return MultiOutputRegressor(
        estimator=XGBRegressor(**XGB_CONFIG),
        n_jobs=1,
    )


def main():

    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent

    DATA_PATH = (
        CURRENT_DIR.parent.parent
        / "data" / "raw" / "ETTh1.csv"
    )

    CHECKPOINT_DIR = (
        CURRENT_DIR.parent.parent
        / "results" / "checkpoints" / "xgboost"
    )

    # --- 实验参数 ---
    lookback = 168
    horizon = 24

    # --- 数据准备 ---
    df = load_dataset(DATA_PATH, "date")
    values = df["OT"].to_numpy()

    train_end, val_end, test_end = get_split_boundaries(len(df))
    train_starts, _, _ = get_split_starts(train_end,val_end,test_end,lookback,horizon,)
    X_train, Y_train = make_windows(values,train_starts,lookback,horizon,)

    print("Training data:")
    print("X_train:", X_train.shape)
    print("Y_train:", Y_train.shape)

    # ==========================================
    # 1. Absolute XGBoost
    # ==========================================

    print("\n开始训练 Absolute XGBoost...")

    model_absolute = build_xgb_model()

    model_absolute.fit(
        X_train,
        Y_train,
    )

    absolute_path = (
        CHECKPOINT_DIR / "xgboost_absolute.joblib"
    )

    save_joblib_model(
        model_absolute,
        absolute_path,
    )

    print("Absolute XGBoost 训练完成。")
    print(f"模型保存位置: {absolute_path}")

    # ==========================================
    # 2. Delta XGBoost
    # ==========================================

    print("\n开始训练 Delta XGBoost...")

    X_train_delta, Y_train_delta, anchor_train = (
        make_delta_data(X_train, Y_train)
    )

    model_delta = build_xgb_model()

    model_delta.fit(
        X_train_delta,
        Y_train_delta,
    )

    delta_path = (
        CHECKPOINT_DIR / "xgboost_delta.joblib"
    )

    save_joblib_model(
        model_delta,
        delta_path,
    )

    print("Delta XGBoost 训练完成。")
    print(f"模型保存位置: {delta_path}")

    print("\n全部训练完成！")


if __name__ == "__main__":
    main()

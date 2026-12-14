from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.preprocessing import (
    make_delta_data,
    inverse_delta_transform,
)
from time_series_forecasting.persistence import (
    load_joblib_model,
)
from time_series_forecasting.analyze import (
    calculate_metrics,
    calculate_metrics_by_horizon
)


def scale_windows(X, Y, alpha):
    """以窗口最后一个值为基准缩放波动"""
    anchor = X[:, -1, None]  # 取每个窗口的最后一个值作为 anchor

    X_scaled = anchor + alpha * (X - anchor)
    Y_scaled = anchor + alpha * (Y - anchor)

    return X_scaled, Y_scaled


def main():
    # --- 路径配置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    CHECKPOINT_DIR = CURRENT_DIR.parent.parent / "results" / "checkpoints"

    # --- 实验参数 ---
    lookback = 168
    horizon = 24

    # --- 数据准备 ---
    df = load_dataset(DATA_PATH, "date")
    train_end, val_end, test_end = get_split_boundaries(len(df))
    _, val_starts, _ = get_split_starts(
        train_end, val_end, test_end, lookback, horizon
    )

    values = df["OT"].to_numpy()
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)

    # --- 加载模型 ---
    model_xgb_absolute = load_joblib_model(
        CHECKPOINT_DIR / "xgboost" / "xgboost_absolute.joblib"
    )
    model_xgb_delta = load_joblib_model(
        CHECKPOINT_DIR / "xgboost" / "xgboost_delta.joblib"
    )

    # --- 波动缩放实验 ---
    alphas = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]

    records = []

    for alpha in alphas:
        X_val_scaled, Y_val_scaled = scale_windows(X_val, Y_val, alpha)

        # 1. 计算 Anchor MAE (基线难度)(实际上即Lastvalue预测)
        X_val_delta, _, anchor_val = make_delta_data(X_val_scaled, Y_val_scaled)
        
        # Anchor 预测：直接以 anchor 填充未来 horizon 步
        y_pred_anchor = np.repeat(anchor_val, horizon, axis=1) 
        
        anchor_metrics = calculate_metrics(Y_val_scaled, y_pred_anchor)
        anchor_mae = anchor_metrics["mae"]

        # 2. Absolute 模型预测
        y_pred_absolute = model_xgb_absolute.predict(X_val_scaled)
        absolute_metrics = calculate_metrics(Y_val_scaled, y_pred_absolute)
        absolute_mae = absolute_metrics["mae"]

        # 3. Delta 模型预测
        y_pred_delta = model_xgb_delta.predict(X_val_delta)
        y_pred_delta = inverse_delta_transform(y_pred_delta, anchor_val)
        delta_metrics = calculate_metrics(Y_val_scaled, y_pred_delta)

        # 4. 计算 Skill Score
        absolute_skill = 1 - (absolute_mae / anchor_mae) if anchor_mae > 0 else 0
        delta_mae = delta_metrics["mae"]
        delta_skill = 1 - (delta_mae / anchor_mae) if anchor_mae > 0 else 0

        # 5. 验证 Anchor MAE 的理论缩放关系
        expected_anchor_mae = (
        alpha * np.mean(
            np.abs(Y_val - X_val[:, -1, None])
        )
        )

        assert np.isclose(
            anchor_mae,
            expected_anchor_mae,
            atol=1e-8
        ), "Anchor MAE 不符合理论缩放关系"

        # 记录结果
        records.append({
            "alpha": alpha,
            "anchor_mae": anchor_mae,
            "anchor_rmse": anchor_metrics["rmse"],
            "anchor_bias": anchor_metrics["bias"],
            "absolute_mae": absolute_mae,
            "absolute_rmse": absolute_metrics["rmse"],
            "absolute_bias": absolute_metrics["bias"],
            "delta_mae": delta_mae,
            "delta_rmse": delta_metrics["rmse"],
            "delta_bias": delta_metrics["bias"],
            "absolute_skill": absolute_skill,
            "delta_skill": delta_skill,
        })

    # --- 输出结果表 ---
    results = pd.DataFrame(records)
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # --- 绘图 ---
    plt.figure(figsize=(15, 5))

    # 图 1: 绝对 MAE 与 Anchor MAE
    plt.subplot(1, 3, 1)
    plt.plot(alphas, results["anchor_mae"], marker="s", linestyle="--", color="gray", label="Anchor (Baseline)")
    plt.plot(alphas, results["absolute_mae"], marker="o", label="Absolute")
    plt.plot(alphas, results["delta_mae"], marker="o", label="Delta")
    plt.xlabel("Volatility Scaling Factor (alpha)")
    plt.ylabel("MAE")
    plt.title("Model MAE vs Anchor MAE")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 图 2: Skill Score 对比
    plt.subplot(1, 3, 2)
    plt.plot(alphas, results["absolute_skill"], marker="o", label="Absolute")
    plt.plot(alphas, results["delta_skill"], marker="o", label="Delta")
    plt.axhline(0, color="red", linestyle="--", linewidth=1, label="Baseline (Anchor)")
    plt.xlabel("Volatility Scaling Factor (alpha)")
    plt.ylabel("Skill Score (vs Anchor)")
    plt.title("Impact of Volatility Scaling on Skill Score")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 图 3: 相对 Anchor 的误差改善率 (1 - Skill Score)
    plt.subplot(1, 3, 3)
    plt.plot(alphas, 1 - results["absolute_skill"], marker="o", label="Absolute")
    plt.plot(alphas, 1 - results["delta_skill"], marker="o", label="Delta")
    plt.xlabel("Volatility Scaling Factor (alpha)")
    plt.ylabel("Relative Error (Model MAE / Anchor MAE)")
    plt.title("Relative Error vs Anchor")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    


if __name__ == "__main__":
    main()
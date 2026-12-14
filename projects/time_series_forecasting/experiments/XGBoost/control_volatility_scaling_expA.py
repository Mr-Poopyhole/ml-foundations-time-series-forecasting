from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm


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

    horizon_records = []

    for alpha in alphas:
        X_val_scaled, Y_val_scaled = scale_windows(X_val, Y_val, alpha)

        # 1. 计算 Anchor MAE (基线难度)(实际上即Lastvalue预测)
        X_val_delta, _, anchor_val = make_delta_data(X_val_scaled, Y_val_scaled)
        
        # Anchor 预测：直接以 anchor 填充未来 horizon 步
        y_pred_anchor = np.repeat(anchor_val, horizon, axis=1) 
        
        # 2. Absolute 模型预测
        y_pred_absolute = model_xgb_absolute.predict(X_val_scaled)
        
        # 3. Delta 模型预测
        y_pred_delta = model_xgb_delta.predict(X_val_delta)
        y_pred_delta = inverse_delta_transform(y_pred_delta, anchor_val)
        
        # ===== 按 Horizon 分析 =====
        anchor_metrics_h = calculate_metrics_by_horizon(Y_val_scaled, y_pred_anchor)
        absolute_metrics_h = calculate_metrics_by_horizon(Y_val_scaled, y_pred_absolute)
        delta_metrics_h = calculate_metrics_by_horizon(Y_val_scaled, y_pred_delta)

        anchor_mae_h = anchor_metrics_h["mae"]       # shape: (horizon,)
        absolute_mae_h = absolute_metrics_h["mae"]
        delta_mae_h = delta_metrics_h["mae"]

        # 按 horizon 的 Skill Score，避免除零
        with np.errstate(divide="ignore", invalid="ignore"):
            absolute_skill_h = np.where(anchor_mae_h > 0, 1 - absolute_mae_h / anchor_mae_h, 0.0)
            delta_skill_h = np.where(anchor_mae_h > 0, 1 - delta_mae_h / anchor_mae_h, 0.0)

        horizon_records.append({
            "alpha": alpha,
            "anchor_mae_h": anchor_mae_h,
            "absolute_mae_h": absolute_mae_h,
            "delta_mae_h": delta_mae_h,
            "absolute_skill_h": absolute_skill_h,
            "delta_skill_h": delta_skill_h,
        })

    
    # ===================== 按 Horizon 的 Volatility Scaling 分析 =====================
    n_alpha = len(alphas)
    h_steps = np.arange(1, horizon + 1)

    # 矩阵形状: (n_alpha, horizon)
    anchor_mae_mat = np.vstack([r["anchor_mae_h"] for r in horizon_records])
    absolute_mae_mat = np.vstack([r["absolute_mae_h"] for r in horizon_records])
    delta_mae_mat = np.vstack([r["delta_mae_h"] for r in horizon_records])
    absolute_skill_mat = np.vstack([r["absolute_skill_h"] for r in horizon_records])
    delta_skill_mat = np.vstack([r["delta_skill_h"] for r in horizon_records])

    # ---------- 图 4: Skill Score 热力图 (Alpha × Horizon) ----------
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    skill_vmax = max(np.abs(absolute_skill_mat).max(), np.abs(delta_skill_mat).max())
    norm = TwoSlopeNorm(vmin=-skill_vmax, vcenter=0, vmax=skill_vmax)
    cmap = "RdBu_r"  # 红=不如基线, 蓝=优于基线

    for ax, mat, title in [
        (axes[0], absolute_skill_mat, "Absolute: Skill Score by Horizon"),
        (axes[1], delta_skill_mat, "Delta: Skill Score by Horizon"),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm,
                       extent=[0.5, horizon + 0.5, n_alpha - 0.5, -0.5])
        ax.set_xlabel("Forecast Horizon (step)")
        ax.set_ylabel("Volatility Scaling Factor (alpha)")
        ax.set_yticks(range(n_alpha))
        ax.set_yticklabels([f"{a:.2f}" for a in alphas])
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Skill Score")

    plt.tight_layout()
    plt.savefig("skill_score_heatmap_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ---------- 图 5: 不同 alpha 下 MAE 随 Horizon 的变化 ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 选几个代表性 alpha 画线
    highlight_alphas = [0.50, 1.00, 1.50, 2.00]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(highlight_alphas)))

    for ax, mat, title in [
        (axes[0], anchor_mae_mat, "Anchor MAE"),
        (axes[1], absolute_mae_mat, "Absolute MAE"),
        (axes[2], delta_mae_mat, "Delta MAE"),
    ]:
        for a, c in zip(highlight_alphas, colors):
            idx = alphas.index(a)
            ax.plot(h_steps, mat[idx], marker="o", markersize=3, color=c, label=f"α={a:.2f}")
        ax.set_xlabel("Forecast Horizon (step)")
        ax.set_ylabel("MAE")
        ax.set_title(f"{title} vs Horizon")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("mae_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ---------- 图 6: Skill Score 随 Horizon 的变化 (选定 alpha) ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, mat, title in [
        (axes[0], absolute_skill_mat, "Absolute"),
        (axes[1], delta_skill_mat, "Delta"),
    ]:
        for a, c in zip(highlight_alphas, colors):
            idx = alphas.index(a)
            ax.plot(h_steps, mat[idx], marker="o", markersize=3, color=c, label=f"α={a:.2f}")
        ax.axhline(0, color="red", linestyle="--", linewidth=1, label="Baseline")
        ax.set_xlabel("Forecast Horizon (step)")
        ax.set_ylabel("Skill Score (vs Anchor)")
        ax.set_title(f"{title}: Skill Score vs Horizon")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("skill_score_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ---------- 输出按 horizon 的汇总表（可选） ----------
    print("\n=== Per-Horizon Skill Score (Absolute) ===")
    df_abs_skill = pd.DataFrame(absolute_skill_mat, index=[f"α={a:.2f}" for a in alphas],
                                columns=[f"h{h}" for h in h_steps])
    print(df_abs_skill.to_string(float_format=lambda x: f"{x:+.4f}"))

    print("\n=== Per-Horizon Skill Score (Delta) ===")
    df_delta_skill = pd.DataFrame(delta_skill_mat, index=[f"α={a:.2f}" for a in alphas],
                                  columns=[f"h{h}" for h in h_steps])
    print(df_delta_skill.to_string(float_format=lambda x: f"{x:+.4f}"))

    

if __name__ == "__main__":
    main()
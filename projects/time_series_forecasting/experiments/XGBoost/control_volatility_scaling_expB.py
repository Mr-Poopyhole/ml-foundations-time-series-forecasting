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

    # ===== 按训练集变化幅度 D_i 确定分桶边界 =====
    train_starts = np.arange(lookback, train_end - horizon + 1)
    X_train, Y_train = make_windows(values, train_starts, lookback, horizon)

    # 训练集每样本未来 H 步平均变化幅度
    anchor_train = X_train[:, -1, None]                    # (N_train, 1)
    D_train = np.mean(np.abs(Y_train - anchor_train), axis=1)  # (N_train,)

    # 分位数边界
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    bin_edges = np.quantile(D_train, quantiles)
    # 避免边界重复（训练集 D 高度集中时）
    bin_edges = np.unique(bin_edges)
    n_bins = len(bin_edges) - 1
    print("训练集 D_i 分位数边界:", bin_edges)
    print(f"实际分桶数量: {n_bins}")

    # 使用未缩放的验证集计算每个样本的 D_i，并固定分配 bin_id
    anchor_val_raw = X_val[:, -1, None]
    D_val_raw = np.mean(np.abs(Y_val - anchor_val_raw), axis=1)

    bin_idx = np.digitize(D_val_raw, bin_edges[1:-1], right=False)  # 0..n_bins-1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # 每个样本获得一个固定的 bin_id，之后无论 α 如何变化，都不再改变分组

    # --- 加载模型 ---
    model_xgb_absolute = load_joblib_model(
        CHECKPOINT_DIR / "xgboost" / "xgboost_absolute.joblib"
    )
    model_xgb_delta = load_joblib_model(
        CHECKPOINT_DIR / "xgboost" / "xgboost_delta.joblib"
    )

    # --- 波动缩放实验 ---
    alphas = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]
    bin_records = []

    # ★ 第三步：执行不同 α 的实验
    for alpha in alphas:
        X_val_scaled, Y_val_scaled = scale_windows(X_val, Y_val, alpha)

        # 1. 计算 Anchor MAE
        X_val_delta, _, anchor_val = make_delta_data(X_val_scaled, Y_val_scaled)

        y_pred_anchor = np.repeat(anchor_val, horizon, axis=1)

        # 2. Absolute 模型预测
        y_pred_absolute = model_xgb_absolute.predict(X_val_scaled)

        # 3. Delta 模型预测
        y_pred_delta = model_xgb_delta.predict(X_val_delta)
        y_pred_delta = inverse_delta_transform(y_pred_delta, anchor_val)

        # 逐样本绝对误差（基于缩放后数据）
        abs_err_anchor = np.mean(np.abs(Y_val_scaled - y_pred_anchor), axis=1)
        abs_err_absolute = np.mean(np.abs(Y_val_scaled - y_pred_absolute), axis=1)
        abs_err_delta = np.mean(np.abs(Y_val_scaled - y_pred_delta), axis=1)

        # 按原始 bin_id 统计（不再根据 alpha 重新计算 D_val_scaled）
        for b in range(n_bins):
            mask = bin_idx == b
            n_samples = int(mask.sum())
            
            # 计算该桶在当前 alpha 下的平均 D（仅用于展示，方便确认波动是否随 alpha 按预期放大）
            mean_D_current = np.mean(np.abs(Y_val_scaled[mask] - X_val_scaled[mask, -1, None])) if n_samples > 0 else np.nan

            if n_samples == 0:
                bin_records.append({
                    "alpha": alpha, "bin": b,
                    "bin_left": bin_edges[b], "bin_right": bin_edges[b + 1],
                    "n_samples": 0, "mean_D": np.nan,
                    "anchor_mae": np.nan, "absolute_mae": np.nan, "delta_mae": np.nan,
                    "absolute_skill": np.nan, "delta_skill": np.nan,
                })
                continue

            anchor_mae_b = abs_err_anchor[mask].mean()
            absolute_mae_b = abs_err_absolute[mask].mean()
            delta_mae_b = abs_err_delta[mask].mean()

            # 当 anchor_mae 极小时避免除零
            if anchor_mae_b > 1e-8:
                absolute_skill_b = 1 - absolute_mae_b / anchor_mae_b
                delta_skill_b = 1 - delta_mae_b / anchor_mae_b
            else:
                absolute_skill_b = np.nan
                delta_skill_b = np.nan

            bin_records.append({
                "alpha": alpha, "bin": b,
                "bin_left": bin_edges[b], "bin_right": bin_edges[b + 1],
                "n_samples": n_samples, "mean_D": mean_D_current,
                "anchor_mae": anchor_mae_b,
                "absolute_mae": absolute_mae_b,
                "delta_mae": delta_mae_b,
                "absolute_skill": absolute_skill_b,
                "delta_skill": delta_skill_b,
            })

    # ===================== 按变化幅度 D_i 分桶分析 =====================
    bin_df = pd.DataFrame(bin_records)

    print("\n=== 按 D_i 分桶统计（按 alpha 分组，固定 bin_id） ===")
    for a in alphas:
        sub = bin_df[bin_df["alpha"] == a].copy()
        sub["bin_range"] = sub.apply(
            lambda r: f"[{r['bin_left']:.3f}, {r['bin_right']:.3f})", axis=1
        )
        cols = ["bin_range", "n_samples", "mean_D", "anchor_mae",
                "absolute_mae", "delta_mae", "absolute_skill", "delta_skill"]
        print(f"\n--- alpha = {a:.2f} ---")
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---------- 图 7: 各桶 MAE 对比（选 alpha=1.00 代表性展示） ----------
    rep_alpha = 1.00
    sub = bin_df[bin_df["alpha"] == rep_alpha].copy()
    sub = sub.sort_values("bin")
    bin_labels = [f"Q{i+1}" for i in sub["bin"]]

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    x = np.arange(len(sub))
    width = 0.25
    axes[0].bar(x - width, sub["anchor_mae"], width, label="Anchor", color="gray", alpha=0.8)
    axes[0].bar(x, sub["absolute_mae"], width, label="Absolute", color="tab:blue")
    axes[0].bar(x + width, sub["delta_mae"], width, label="Delta", color="tab:orange")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bin_labels)
    axes[0].set_xlabel("D_i Bin (训练集分位数, 固定分组)")
    axes[0].set_ylabel("MAE")
    axes[0].set_title(f"MAE by D_i Bin (alpha={rep_alpha:.2f})")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    # 右图：分桶样本量 + 平均 D
    ax2 = axes[1]
    ax2.bar(x, sub["n_samples"], width=0.5, color="tab:green", alpha=0.7, label="n_samples")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_labels)
    ax2.set_xlabel("D_i Bin")
    ax2.set_ylabel("Sample Count")
    ax2.set_title("Sample Count per Bin")
    ax2.grid(True, alpha=0.3, axis="y")
    for xi, n, d in zip(x, sub["n_samples"], sub["mean_D"]):
        if not np.isnan(d):
            ax2.text(xi, n, f"n={int(n)}\nD̄={d:.2f}", ha="center", va="bottom", fontsize=8)
        else:
            ax2.text(xi, n, f"n={int(n)}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.show()

    # ---------- 图 8: Skill Score 随 D_i 桶的变化（所有 alpha） ----------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(alphas)))

    for ax, col, title in [
        (axes[0], "absolute_skill", "Absolute: Skill Score by D_i Bin"),
        (axes[1], "delta_skill", "Delta: Skill Score by D_i Bin"),
    ]:
        for a, c in zip(alphas, cmap):
            sub_a = bin_df[bin_df["alpha"] == a].sort_values("bin")
            ax.plot(range(len(sub_a)), sub_a[col], marker="o", color=c,
                    label=f"α={a:.2f}", alpha=0.85)
        ax.axhline(0, color="red", linestyle="--", linewidth=1, label="Baseline")
        ax.set_xticks(range(n_bins))
        ax.set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
        ax.set_xlabel("D_i Bin (训练集分位数, 固定分组)")
        ax.set_ylabel("Skill Score (vs Anchor)")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    # plt.savefig("skill_score_by_D_bin.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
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
    anchor = X[:, -1, None]

    X_scaled = anchor + alpha * (X - anchor)
    Y_scaled = anchor + alpha * (Y - anchor)

    return X_scaled, Y_scaled


def quantile_stats(skill_arr):
    """返回 (q25, median, q75, skill>0 比例)"""
    if len(skill_arr) == 0:
        return np.nan, np.nan, np.nan, np.nan
    q25, med, q75 = np.percentile(skill_arr, [25, 50, 75])
    pos_ratio = float(np.mean(skill_arr > 0))
    return q25, med, q75, pos_ratio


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

    anchor_train = X_train[:, -1, None]
    D_train = np.mean(np.abs(Y_train - anchor_train), axis=1)

    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    bin_edges = np.quantile(D_train, quantiles)
    bin_edges = np.unique(bin_edges)
    n_bins = len(bin_edges) - 1
    print("训练集 D_i 分位数边界:", bin_edges)
    print(f"实际分桶数量: {n_bins}")

    # 验证集固定分组
    anchor_val_raw = X_val[:, -1, None]
    D_val_raw = np.mean(np.abs(Y_val - anchor_val_raw), axis=1)
    bin_idx = np.digitize(D_val_raw, bin_edges[1:-1], right=False)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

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

    # 用于后续箱线图/小提琴图：记录每个 alpha、每个 bin 的样本级 skill 列表
    sample_skill_store = {
        "absolute": {a: {b: [] for b in range(n_bins)} for a in alphas},
        "delta":    {a: {b: [] for b in range(n_bins)} for a in alphas},
    }

    for alpha in alphas:
        X_val_scaled, Y_val_scaled = scale_windows(X_val, Y_val, alpha)

        # 1. Anchor 预测
        X_val_delta, _, anchor_val = make_delta_data(X_val_scaled, Y_val_scaled)
        y_pred_anchor = np.repeat(anchor_val, horizon, axis=1)

        # 2. Absolute 模型
        y_pred_absolute = model_xgb_absolute.predict(X_val_scaled)

        # 3. Delta 模型
        y_pred_delta = model_xgb_delta.predict(X_val_delta)
        y_pred_delta = inverse_delta_transform(y_pred_delta, anchor_val)

        # ===== 任务 1：逐样本误差分量 =====
        # error = pred - true
        err_anchor   = y_pred_anchor   - Y_val_scaled
        err_absolute = y_pred_absolute - Y_val_scaled
        err_delta    = y_pred_delta    - Y_val_scaled

        # 样本级绝对误差（平均到 horizon）→ 用于 skill
        abs_err_anchor   = np.mean(np.abs(err_anchor),   axis=1)
        abs_err_absolute = np.mean(np.abs(err_absolute), axis=1)
        abs_err_delta    = np.mean(np.abs(err_delta),    axis=1)

        # ===== 任务 2：样本级 Skill =====
        # S_i = 1 - MAE_model_i / MAE_anchor_i
        with np.errstate(divide="ignore", invalid="ignore"):
            skill_abs_sample = np.where(
                abs_err_anchor > 1e-8,
                1.0 - abs_err_absolute / abs_err_anchor,
                np.nan,
            )
            skill_delta_sample = np.where(
                abs_err_anchor > 1e-8,
                1.0 - abs_err_delta / abs_err_anchor,
                np.nan,
            )

        for b in range(n_bins):
            mask = bin_idx == b
            n_samples = int(mask.sum())

            mean_D_current = (
                np.mean(np.abs(Y_val_scaled[mask] - X_val_scaled[mask, -1, None]))
                if n_samples > 0 else np.nan
            )

            if n_samples == 0:
                bin_records.append({
                    "alpha": alpha, "bin": b,
                    "bin_left": bin_edges[b], "bin_right": bin_edges[b + 1],
                    "n_samples": 0, "mean_D": np.nan,
                    "anchor_mae": np.nan, "anchor_rmse": np.nan, "anchor_bias": np.nan,
                    "absolute_mae": np.nan, "absolute_rmse": np.nan, "absolute_bias": np.nan,
                    "delta_mae": np.nan, "delta_rmse": np.nan, "delta_bias": np.nan,
                    "absolute_skill": np.nan, "delta_skill": np.nan,
                    # 任务 2 汇总
                    "absolute_skill_q25": np.nan, "absolute_skill_median": np.nan,
                    "absolute_skill_q75": np.nan, "absolute_skill_pos_ratio": np.nan,
                    "delta_skill_q25": np.nan, "delta_skill_median": np.nan,
                    "delta_skill_q75": np.nan, "delta_skill_pos_ratio": np.nan,
                })
                continue

            # 任务 1：各桶 Bias / RMSE / MAE
            anchor_mae_b   = abs_err_anchor[mask].mean()
            absolute_mae_b = abs_err_absolute[mask].mean()
            delta_mae_b    = abs_err_delta[mask].mean()

            anchor_rmse_b   = np.sqrt(np.mean(err_anchor[mask] ** 2))
            absolute_rmse_b = np.sqrt(np.mean(err_absolute[mask] ** 2))
            delta_rmse_b    = np.sqrt(np.mean(err_delta[mask] ** 2))

            # Bias: 对每个样本误差先按 horizon 取平均，再对样本取平均
            anchor_bias_b   = np.mean(np.mean(err_anchor[mask],   axis=1))
            absolute_bias_b = np.mean(np.mean(err_absolute[mask], axis=1))
            delta_bias_b    = np.mean(np.mean(err_delta[mask],    axis=1))

            # 兼容原脚本：整体 skill
            if anchor_mae_b > 1e-8:
                absolute_skill_b = 1 - absolute_mae_b / anchor_mae_b
                delta_skill_b    = 1 - delta_mae_b    / anchor_mae_b
            else:
                absolute_skill_b = np.nan
                delta_skill_b    = np.nan

            # 任务 2：样本级 skill 的分布统计
            abs_skill_b   = skill_abs_sample[mask]
            delta_skill_b_samples = skill_delta_sample[mask]

            abs_skill_b = abs_skill_b[~np.isnan(abs_skill_b)]
            delta_skill_b_samples = delta_skill_b_samples[~np.isnan(delta_skill_b_samples)]

            sample_skill_store["absolute"][alpha][b] = abs_skill_b
            sample_skill_store["delta"][alpha][b]    = delta_skill_b_samples

            a_q25, a_med, a_q75, a_pos = quantile_stats(abs_skill_b)
            d_q25, d_med, d_q75, d_pos = quantile_stats(delta_skill_b_samples)

            bin_records.append({
                "alpha": alpha, "bin": b,
                "bin_left": bin_edges[b], "bin_right": bin_edges[b + 1],
                "n_samples": n_samples, "mean_D": mean_D_current,
                "anchor_mae": anchor_mae_b, "anchor_rmse": anchor_rmse_b, "anchor_bias": anchor_bias_b,
                "absolute_mae": absolute_mae_b, "absolute_rmse": absolute_rmse_b, "absolute_bias": absolute_bias_b,
                "delta_mae": delta_mae_b, "delta_rmse": delta_rmse_b, "delta_bias": delta_bias_b,
                "absolute_skill": absolute_skill_b, "delta_skill": delta_skill_b,
                "absolute_skill_q25": a_q25, "absolute_skill_median": a_med,
                "absolute_skill_q75": a_q75, "absolute_skill_pos_ratio": a_pos,
                "delta_skill_q25": d_q25, "delta_skill_median": d_med,
                "delta_skill_q75": d_q75, "delta_skill_pos_ratio": d_pos,
            })

    bin_df = pd.DataFrame(bin_records)

    # ===================== 打印：任务 1 & 任务 2 =====================
    print("\n=== 按 D_i 分桶统计（Bias / RMSE / MAE / 样本级 Skill 分布）===")
    for a in alphas:
        sub = bin_df[bin_df["alpha"] == a].copy()
        sub["bin_range"] = sub.apply(
            lambda r: f"[{r['bin_left']:.3f}, {r['bin_right']:.3f})", axis=1
        )
        cols = [
            "bin_range", "n_samples", "mean_D",
            "anchor_bias", "absolute_bias", "delta_bias",
            "anchor_rmse", "absolute_rmse", "delta_rmse",
            "anchor_mae",  "absolute_mae",  "delta_mae",
            "absolute_skill_median", "delta_skill_median",
            "absolute_skill_pos_ratio", "delta_skill_pos_ratio",
        ]
        print(f"\n--- alpha = {a:.2f} ---")
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 保存表格，便于后续写报告
    #bin_df.to_csv("expB2_bin_metrics.csv", index=False)


    # ===================== 图 9 (新增): 任务 3 - Skill 分布箱线图 =====================
    # 选 α=1.00 代表性展示；如果希望看全部 α，可改成循环。
    rep_alpha = 1.00

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 9a. Absolute: 各桶 skill 分布
    abs_data = [sample_skill_store["absolute"][rep_alpha][b] for b in range(n_bins)]
    axes[0].boxplot(abs_data, tick_labels=[f"Q{i+1}" for i in range(n_bins)], showfliers=False)
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("D_i Bin")
    axes[0].set_ylabel("Sample-level Skill $S_i$")
    axes[0].set_title(f"Absolute: Sample-level Skill by Bin (α={rep_alpha:.2f})")
    axes[0].grid(True, alpha=0.3, axis="y")

    # 9b. Delta: 各桶 skill 分布
    delta_data = [sample_skill_store["delta"][rep_alpha][b] for b in range(n_bins)]
    axes[1].boxplot(delta_data, tick_labels=[f"Q{i+1}" for i in range(n_bins)], showfliers=False)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlabel("D_i Bin")
    axes[1].set_ylabel("Sample-level Skill $S_i$")
    axes[1].set_title(f"Delta: Sample-level Skill by Bin (α={rep_alpha:.2f})")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    # plt.savefig("expB2_skill_boxplot_by_D_bin.png", dpi=150, bbox_inches="tight")
    plt.show()

    # 可选：小提琴图版本（若箱线图不够直观）
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].violinplot(abs_data, showmedians=True)
    axes[0].set_xticks(range(1, n_bins + 1))
    axes[0].set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel("D_i Bin")
    axes[0].set_ylabel("Sample-level Skill $S_i$")
    axes[0].set_title(f"Absolute: Skill Distribution (α={rep_alpha:.2f})")

    axes[1].violinplot(delta_data, showmedians=True)
    axes[1].set_xticks(range(1, n_bins + 1))
    axes[1].set_xticklabels([f"Q{i+1}" for i in range(n_bins)])
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlabel("D_i Bin")
    axes[1].set_ylabel("Sample-level Skill $S_i$")
    axes[1].set_title(f"Delta: Skill Distribution (α={rep_alpha:.2f})")

    plt.tight_layout()
    #plt.savefig("expB2_skill_violin_by_D_bin.png", dpi=150, bbox_inches="tight")
    plt.show()

    # ===================== 任务 3 扩展：各桶 skill 分布随 α 的变化 =====================
    # 便于观察"系统误差改善"是否在所有 α 下都成立，而不仅是 α=1。
    fig, axes = plt.subplots(2, len(alphas), figsize=(4 * len(alphas), 7), sharey=True)
    for j, a in enumerate(alphas):
        for i, (name, axis_name) in enumerate([
            ("absolute", "Absolute"), ("delta", "Delta")
        ]):
            data = [sample_skill_store[name][a][b] for b in range(n_bins)]
            axes[i, j].boxplot(data, showfliers=False)
            axes[i, j].axhline(0, color="red", linestyle="--", linewidth=1)
            axes[i, j].set_title(f"{axis_name} α={a:.2f}", fontsize=9)
            axes[i, j].set_xticks(range(1, n_bins + 1))
            axes[i, j].set_xticklabels([f"Q{i+1}" for i in range(n_bins)], fontsize=7)
            axes[i, j].grid(True, alpha=0.3, axis="y")
            if j == 0:
                axes[i, j].set_ylabel("Skill $S_i$")
    plt.suptitle("Sample-level Skill by D_i Bin across α")
    plt.tight_layout()
    # plt.savefig("expB2_skill_by_bin_across_alpha.png", dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
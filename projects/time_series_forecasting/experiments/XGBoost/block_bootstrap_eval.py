from pathlib import Path
import numpy as np
import pandas as pd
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


# ============================================================
# Part 1: 核心实验逻辑（从原脚本改造，收集样本级误差）
# ============================================================
def scale_windows(X, Y, alpha):
    anchor = X[:, -1, None]
    X_scaled = anchor + alpha * (X - anchor)
    Y_scaled = anchor + alpha * (Y - anchor)
    return X_scaled, Y_scaled


def collect_sample_errors(split="val"):
    """
    运行与 expB2 相同的实验流程，但额外返回样本级误差字典，
    供 Block Bootstrap 使用。

    参数
    ----
    split : {"val", "test"}
        选择在验证集还是测试集上收集样本级误差。
        注意：分桶边界 bin_edges 始终只用训练集 D_train 计算。
    """
    assert split in ("val", "test"), f"split 必须是 'val' 或 'test'，收到 {split!r}"

    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    CHECKPOINT_DIR = CURRENT_DIR.parent.parent / "results" / "checkpoints"

    lookback = 168
    horizon = 24

    df = load_dataset(DATA_PATH, "date")
    train_end, val_end, test_end = get_split_boundaries(len(df))
    _, val_starts, test_starts = get_split_starts(
        train_end, val_end, test_end, lookback, horizon
    )

    if split == "val":
        eval_starts = val_starts
    else:
        eval_starts = test_starts

    values = df["OT"].to_numpy()
    X_eval, Y_eval = make_windows(values, eval_starts, lookback, horizon)

    # 按训练集变化幅度 D_i 确定分桶边界（始终只用训练集）
    train_starts = np.arange(lookback, train_end - horizon + 1)
    X_train, Y_train = make_windows(values, train_starts, lookback, horizon)
    anchor_train = X_train[:, -1, None]
    D_train = np.mean(np.abs(Y_train - anchor_train), axis=1)

    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    bin_edges = np.unique(np.quantile(D_train, quantiles))
    n_bins = len(bin_edges) - 1
    print(f"[{split}] 训练集 D_i 分位数边界:", bin_edges)
    print(f"[{split}] 实际分桶数量: {n_bins}")

    # 评估集固定分组（基于原始数据）
    anchor_eval_raw = X_eval[:, -1, None]
    D_eval_raw = np.mean(np.abs(Y_eval - anchor_eval_raw), axis=1)
    bin_idx = np.digitize(D_eval_raw, bin_edges[1:-1], right=False)
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    # 加载模型
    model_xgb_absolute = load_joblib_model(
        CHECKPOINT_DIR / "xgboost" / "xgboost_absolute.joblib"
    )
    model_xgb_delta = load_joblib_model(
        CHECKPOINT_DIR / "xgboost" / "xgboost_delta.joblib"
    )

    alphas = [0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00]

    # sample_errors[alpha][name] = 样本级平均绝对误差 (n_samples,)
    sample_errors = {
        a: {"anchor": None, "absolute": None, "delta": None} for a in alphas
    }

    for alpha in alphas:
        X_eval_scaled, Y_eval_scaled = scale_windows(X_eval, Y_eval, alpha)

        X_eval_delta, _, anchor_eval = make_delta_data(X_eval_scaled, Y_eval_scaled)
        y_pred_anchor = np.repeat(anchor_eval, horizon, axis=1)
        y_pred_absolute = model_xgb_absolute.predict(X_eval_scaled)
        y_pred_delta = model_xgb_delta.predict(X_eval_delta)
        y_pred_delta = inverse_delta_transform(y_pred_delta, anchor_eval)

        # 样本级平均绝对误差
        sample_errors[alpha]["anchor"] = np.mean(
            np.abs(y_pred_anchor - Y_eval_scaled), axis=1
        )
        sample_errors[alpha]["absolute"] = np.mean(
            np.abs(y_pred_absolute - Y_eval_scaled), axis=1
        )
        sample_errors[alpha]["delta"] = np.mean(
            np.abs(y_pred_delta - Y_eval_scaled), axis=1
        )

    return sample_errors, bin_idx, n_bins


# ============================================================
# Part 2: Moving Block Bootstrap
# ============================================================
def moving_block_bootstrap_indices(n_samples, block_size, n_bootstraps=1000, seed=42):
    """
    生成 Moving Block Bootstrap 的索引。

    按时间顺序将序列划分为连续块，以块为单位有放回抽样，
    拼接后再截断至原样本长度，以保留时间序列的自相关结构。
    """
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_samples / block_size))
    block_starts = np.arange(0, n_samples - block_size + 1)

    bootstrap_indices = []
    for _ in range(n_bootstraps):
        sampled_starts = rng.choice(block_starts, size=n_blocks, replace=True)
        idx = []
        for start in sampled_starts:
            idx.extend(range(start, start + block_size))
        bootstrap_indices.append(np.array(idx[:n_samples]))

    return bootstrap_indices


def run_block_bootstrap(sample_errors, bin_idx, n_bins,
                        block_size=24, n_bootstraps=1000,
                        target_alpha=1.00, split="val",
                        paired_test=True):
    """
    对每个 D_i 分桶，用 Block Bootstrap 估计：
      - Aggregate Skill = 1 - MAE_model / MAE_anchor
      - Positive Ratio   = P(S_i > 0)
      - 配对差异 Delta - Absolute 的 skill 差（及 95% CI、p 值）

    配对做法：同一 boot_idx 同时作用于 absolute 和 delta 的样本级误差，
    保证每个 bootstrap 样本内两者是配对的。
    """
    n_samples = len(bin_idx)
    bootstrap_indices = moving_block_bootstrap_indices(
        n_samples, block_size, n_bootstraps
    )

    abs_err_anchor = sample_errors[target_alpha]["anchor"]
    abs_err_absolute = sample_errors[target_alpha]["absolute"]
    abs_err_delta = sample_errors[target_alpha]["delta"]

    results = {
        "alpha": [], "bin": [],
        "absolute_skill": [], "delta_skill": [],
        "absolute_pos_ratio": [], "delta_pos_ratio": [],
        "paired_skill_diff": [],      # delta_skill - absolute_skill（配对）
        "paired_mae_diff": [],        # MAE_absolute - MAE_delta（配对，>0 表示 delta 更好）
    }

    print(f"[{split}] 正在进行 {n_bootstraps} 次 Block Bootstrap "
          f"(Block Size = {block_size}, n_samples = {n_samples})...")

    for boot_idx in bootstrap_indices:
        boot_bin_idx = bin_idx[boot_idx]
        boot_err_anchor = abs_err_anchor[boot_idx]
        boot_err_absolute = abs_err_absolute[boot_idx]
        boot_err_delta = abs_err_delta[boot_idx]

        for b in range(n_bins):
            mask = boot_bin_idx == b
            if mask.sum() == 0:
                continue

            b_err_anchor = boot_err_anchor[mask]
            b_err_abs = boot_err_absolute[mask]
            b_err_delta = boot_err_delta[mask]

            mae_anchor = np.mean(b_err_anchor)
            mae_abs = np.mean(b_err_abs)
            mae_delta = np.mean(b_err_delta)

            skill_abs = 1.0 - mae_abs / mae_anchor if mae_anchor > 1e-8 else np.nan
            skill_delta = 1.0 - mae_delta / mae_anchor if mae_anchor > 1e-8 else np.nan

            with np.errstate(divide="ignore", invalid="ignore"):
                s_abs_sample = np.where(
                    b_err_anchor > 1e-8, 1.0 - b_err_abs / b_err_anchor, np.nan
                )
                s_delta_sample = np.where(
                    b_err_anchor > 1e-8, 1.0 - b_err_delta / b_err_anchor, np.nan
                )

            valid_s_abs = s_abs_sample[~np.isnan(s_abs_sample)]
            valid_s_delta = s_delta_sample[~np.isnan(s_delta_sample)]

            pos_ratio_abs = (
                float(np.mean(valid_s_abs > 0)) if len(valid_s_abs) > 0 else np.nan
            )
            pos_ratio_delta = (
                float(np.mean(valid_s_delta > 0)) if len(valid_s_delta) > 0 else np.nan
            )

            # 配对差异（同一个 mask，保证配对）
            if mae_anchor > 1e-8:
                paired_skill_diff = skill_delta - skill_abs
                paired_mae_diff = mae_abs - mae_delta
            else:
                paired_skill_diff = np.nan
                paired_mae_diff = np.nan

            results["alpha"].append(target_alpha)
            results["bin"].append(b)
            results["absolute_skill"].append(skill_abs)
            results["delta_skill"].append(skill_delta)
            results["absolute_pos_ratio"].append(pos_ratio_abs)
            results["delta_pos_ratio"].append(pos_ratio_delta)
            results["paired_skill_diff"].append(paired_skill_diff)
            results["paired_mae_diff"].append(paired_mae_diff)

    boot_df = pd.DataFrame(results)
    boot_df["split"] = split

    # 汇总：均值 + 95% CI（含配对差异）
    summary_list = []
    for b in range(n_bins):
        b_data = boot_df[boot_df["bin"] == b]
        row = {"split": split, "bin": b}
        for col in [
            "absolute_skill", "delta_skill",
            "absolute_pos_ratio", "delta_pos_ratio",
            "paired_skill_diff", "paired_mae_diff",
        ]:
            row[f"{col}_mean"] = b_data[col].mean()
            row[f"{col}_ci_lower"] = b_data[col].quantile(0.025)
            row[f"{col}_ci_upper"] = b_data[col].quantile(0.975)

        # 配对差异的 bootstrap 双侧 p 值：2 * min(P(diff<=0), P(diff>=0))
        d = b_data["paired_skill_diff"].dropna().to_numpy()
        if len(d) > 0:
            p_left = np.mean(d <= 0)
            p_right = np.mean(d >= 0)
            row["paired_skill_diff_p_value"] = float(min(1.0, 2 * min(p_left, p_right)))
            row["paired_skill_diff_sig"] = bool(
                row["paired_skill_diff_ci_lower"] > 0 or
                row["paired_skill_diff_ci_upper"] < 0
            )
        else:
            row["paired_skill_diff_p_value"] = np.nan
            row["paired_skill_diff_sig"] = False

        summary_list.append(row)

    summary_df = pd.DataFrame(summary_list)
    return summary_df, boot_df



def plot_paired_diff(summary_df, split="val", save_path=None):
    """
    画 Delta - Absolute 的配对 skill 差，95% CI，显著的非零 bin 用 ★ 标记。
    """
    bins = summary_df["bin"] + 1
    x = np.arange(len(bins))

    means = summary_df["paired_skill_diff_mean"].to_numpy()
    lo = summary_df["paired_skill_diff_ci_lower"].to_numpy()
    hi = summary_df["paired_skill_diff_ci_upper"].to_numpy()
    sig = summary_df["paired_skill_diff_sig"].to_numpy()
    pvals = summary_df["paired_skill_diff_p_value"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["seagreen" if s else "gray" for s in sig]
    ax.bar(x, means, color=colors, alpha=0.75, width=0.6,
           yerr=[means - lo, hi - means], capsize=6,
           ecolor="black", error_kw={"linewidth": 1.5})
    ax.axhline(0, color="red", linestyle="--", linewidth=1)

    # 显著 bin 加星标
    for xi, s, p in zip(x, sig, pvals):
        if s and np.isfinite(p):
            y_text = hi[xi - x[0]] if means[xi - x[0]] >= 0 else lo[xi - x[0]]
            offset = 0.02 * (hi.max() - lo.min() if hi.max() > lo.min() else 1)
            ax.text(xi, y_text + (offset if means[xi - x[0]] >= 0 else -offset),
                    f"★ p={p:.3f}", ha="center",
                    va="bottom" if means[xi - x[0]] >= 0 else "top",
                    fontsize=9, color="darkgreen")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i}" for i in bins])
    ax.set_xlabel("D_i Bin")
    ax.set_ylabel("Skill(Delta) - Skill(Absolute)")
    ax.set_title(
        f"[{split.upper()}] Paired Difference Delta - Absolute "
        f"(95% CI, Block Bootstrap)\n"
        f"绿色 = 95% CI 不跨 0（显著）；红色虚线 = 0"
    )
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"配对差异图已保存: {save_path}")
    plt.show()


# ============================================================
# Part 3: 可视化
# ============================================================
def plot_bootstrap_confidence_intervals(summary_df, split="val", save_path=None):
    bins = summary_df["bin"] + 1
    x = np.arange(len(bins))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 图 1: Aggregate Skill
    ax = axes[0]
    for offset, name, color, label in [
        (-width / 2, "absolute_skill", "royalblue", "Absolute"),
        (width / 2, "delta_skill", "darkorange", "Delta"),
    ]:
        means = summary_df[f"{name}_mean"]
        err = [
            means - summary_df[f"{name}_ci_lower"],
            summary_df[f"{name}_ci_upper"] - means,
        ]
        ax.bar(x + offset, means, width, label=label, yerr=err,
               capsize=5, alpha=0.7, color=color)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i}" for i in bins])
    ax.set_xlabel("D_i Bin")
    ax.set_ylabel("Aggregate Skill")
    ax.set_title(f"[{split.upper()}] Aggregate Skill with 95% CI (Block Bootstrap)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # 图 2: Positive Ratio
    ax = axes[1]
    for offset, name, color, label in [
        (-width / 2, "absolute_pos_ratio", "royalblue", "Absolute"),
        (width / 2, "delta_pos_ratio", "darkorange", "Delta"),
    ]:
        means = summary_df[f"{name}_mean"]
        err = [
            means - summary_df[f"{name}_ci_lower"],
            summary_df[f"{name}_ci_upper"] - means,
        ]
        ax.bar(x + offset, means, width, label=label, yerr=err,
               capsize=5, alpha=0.7, color=color)
    ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="0.5 Baseline")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{i}" for i in bins])
    ax.set_xlabel("D_i Bin")
    ax.set_ylabel("Positive Ratio")
    ax.set_title(f"[{split.upper()}] Sample-level Positive Ratio with 95% CI (Block Bootstrap)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图已保存到: {save_path}")
    plt.show()


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    CURRENT_DIR = Path(__file__).resolve().parent
    FIG_DIR = CURRENT_DIR.parent.parent / "results" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    BLOCK_SIZE = 24
    N_BOOTSTRAPS = 1000
    TARGET_ALPHA = 1.00

    all_summary = []
    all_boot = []
    all_paired_tests = []

    for split in ["val", "test"]:
        print("\n" + "=" * 70)
        print(f"开始处理 split = {split}")
        print("=" * 70)

        sample_errors, bin_idx, n_bins = collect_sample_errors(split=split)

        # 方案 A：配对 Block Bootstrap
        summary_df, boot_df = run_block_bootstrap(
            sample_errors, bin_idx, n_bins,
            block_size=BLOCK_SIZE,
            n_bootstraps=N_BOOTSTRAPS,
            target_alpha=TARGET_ALPHA,
            split=split,
        )
        print(f"\n=== [{split}] 配对 Bootstrap 汇总 ===")
        print(summary_df[[
            "split", "bin",
            "paired_skill_diff_mean",
            "paired_skill_diff_ci_lower",
            "paired_skill_diff_ci_upper",
            "paired_skill_diff_p_value",
            "paired_skill_diff_sig",
        ]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


        # 图
        plot_bootstrap_confidence_intervals(
            summary_df, split=split,
            save_path=FIG_DIR / f"block_bootstrap_ci_{split}.png",
        )
        plot_paired_diff(
            summary_df, split=split,
            save_path=FIG_DIR / f"paired_diff_{split}.png",
        )

        all_summary.append(summary_df)
        all_boot.append(boot_df)

    # 保存
    combined_summary = pd.concat(all_summary, ignore_index=True)
    combined_boot = pd.concat(all_boot, ignore_index=True)
    combined_paired = pd.concat(all_paired_tests, ignore_index=True)

    out_dir = FIG_DIR.parent
    combined_summary.to_csv(out_dir / "block_bootstrap_summary.csv", index=False)
    combined_boot.to_csv(out_dir / "block_bootstrap_samples.csv", index=False)
    combined_paired.to_csv(out_dir / "paired_tests.csv", index=False)
    print(f"\n已保存: {out_dir / 'block_bootstrap_summary.csv'}")
    print(f"已保存: {out_dir / 'block_bootstrap_samples.csv'}")
    print(f"已保存: {out_dir / 'paired_tests.csv'}")
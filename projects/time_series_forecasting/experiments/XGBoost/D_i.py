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


def analyze_paired_diff_over_time(sample_errors, split="val", target_alpha=1.00, window_size=168):
    """
    分析配对误差差 d_i 的时间演化。
    
    参数:
    - sample_errors: collect_sample_errors 返回的字典
    - split: "val" 或 "test"
    - target_alpha: 当前分析的 alpha 缩放系数
    - window_size: 滚动平均的窗口大小 (例如 168 代表 7天)
    """
    # 1. 获取样本级 MAE
    mae_abs = sample_errors[target_alpha]["absolute"]
    mae_delta = sample_errors[target_alpha]["delta"]
    
    # 2. 计算配对误差差 d_i (>0 表示 Delta 误差更小，Delta 更好)
    d_i = mae_abs - mae_delta
    n_samples = len(d_i)
    time_idx = np.arange(n_samples)
    
    # 3. 计算滚动平均
    d_series = pd.Series(d_i)
    rolling_mean = d_series.rolling(window=window_size, min_periods=1).mean()
    
    # 4. 绘图
    fig, ax = plt.subplots(figsize=(15, 6))
    
    # 画原始散点 (透明度调低，避免过密)
    ax.scatter(time_idx, d_i, alpha=0.15, color='gray', s=10, label='\(d_i\) (Raw)')
    
    # 画滚动均值线
    ax.plot(time_idx, rolling_mean, color='crimson', linewidth=2, 
            label=f'Rolling Mean (Window={window_size})')
    
    # 零线
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    
    # 统计信息展示
    mean_d = np.mean(d_i)
    median_d = np.median(d_i)
    pos_ratio = np.mean(d_i > 0)
    ax.text(0.02, 0.95, 
            f"Overall Mean: {mean_d:.4f}\nMedian: {median_d:.4f}\nPos Ratio (Delta>Absolute): {pos_ratio:.1%}",
            transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 标出 y=0 附近的颜色带 (可选，让视觉更清晰)
    ax.axhspan(0, max(d_i.max(), rolling_mean.max()), color='green', alpha=0.05)
    ax.axhspan(min(d_i.min(), rolling_mean.min()), 0, color='red', alpha=0.05)
    
    ax.set_title(f"[{split.upper()}] Paired Error Difference \(d_i = MAE_{{Absolute}} - MAE_{{Delta}}\) Over Time")
    ax.set_xlabel("Time Step (Window Index)")
    ax.set_ylabel("\(d_i\) (>0 means Delta is better)")
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.savefig(f"paired_diff_{split}_alpha{target_alpha:.2f}.png", dpi=300)
    plt.tight_layout()
    plt.show()
    
    return d_i, rolling_mean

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
        analyze_paired_diff_over_time(sample_errors, split=split, target_alpha=1.00, window_size=168)

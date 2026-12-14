from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)


def diagnose_splits():
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    
    lookback = 168
    horizon = 24
    
    df = load_dataset(DATA_PATH, "date")
    train_end, val_end, test_end = get_split_boundaries(len(df))
    
    # 获取各个 split 的起始索引
    _, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    train_starts = np.arange(lookback, train_end - horizon + 1)
    
    # 提取原始 OT 序列
    values = df["OT"].to_numpy()
    
    # ---------------------------------------------------------
    # 1. 基础统计量 (原始 OT 序列)
    # ---------------------------------------------------------
    raw_splits = {
        "Train": values[:train_end],
        "Val": values[train_end:val_end],
        "Test": values[val_end:test_end],
    }
    
    print("=" * 60)
    print("1. 基础统计量 (Raw OT Series)")
    print("=" * 60)
    stats_list = []
    for name, seq in raw_splits.items():
        stats_list.append({
            "Split": name,
            "Count": len(seq),
            "Mean": np.mean(seq),
            "Variance": np.var(seq),
            "Std": np.std(seq),
            "Min": np.min(seq),
            "Max": np.max(seq),
        })
    stats_df = pd.DataFrame(stats_list)
    print(stats_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    
    # ---------------------------------------------------------
    # 2. 局部变化幅度 & D_i 分布 (基于滑动窗口)
    # ---------------------------------------------------------
    # 构建窗口
    X_train, Y_train = make_windows(values, train_starts, lookback, horizon)
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)
    X_test, Y_test = make_windows(values, test_starts, lookback, horizon)
    
    splits_windows = {
        "Train": (X_train, Y_train),
        "Val": (X_val, Y_val),
        "Test": (X_test, Y_test),
    }
    
    print("\n" + "=" * 60)
    print("2. 窗口局部变化幅度 & D_i 统计")
    print("=" * 60)
    
    D_dict = {}
    window_stats_list = []
    
    for name, (X, Y) in splits_windows.items():
        anchor = X[:, -1, None]
        # 预测窗内的真实变化幅度 D_i
        D_i = np.mean(np.abs(Y - anchor), axis=1)
        D_dict[name] = D_i
        
        # 历史窗口本身的波动幅度 (局部方差)
        local_std = np.std(X, axis=1)
        
        window_stats_list.append({
            "Split": name,
            "N_Windows": len(D_i),
            "D_i Mean": np.mean(D_i),
            "D_i Median": np.median(D_i),
            "D_i Std": np.std(D_i),
            "D_i Max": np.max(D_i),
            "Local Std Mean": np.mean(local_std), # 历史窗口的平均标准差
        })
        
    window_stats_df = pd.DataFrame(window_stats_list)
    print(window_stats_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    
    # ---------------------------------------------------------
    # 3. 各个 D_i 分组的样本比例
    # ---------------------------------------------------------
    # 使用 Train 的分位数确定边界
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    bin_edges = np.unique(np.quantile(D_dict["Train"], quantiles))
    n_bins = len(bin_edges) - 1
    
    print("\n" + "=" * 60)
    print(f"3. 基于 Train D_i 分位数的分桶边界: {bin_edges}")
    print("=" * 60)
    
    ratio_list = []
    for name in ["Train", "Val", "Test"]:
        D_i = D_dict[name]
        bin_idx = np.digitize(D_i, bin_edges[1:-1], right=False)
        bin_idx = np.clip(bin_idx, 0, n_bins - 1)
        
        counts = np.bincount(bin_idx, minlength=n_bins)
        ratios = counts / len(D_i) * 100
        ratio_list.append({
            "Split": name,
            **{f"Q{i+1} (%)": ratios[i] for i in range(n_bins)},
            "Out of Bounds (%)": np.mean((D_i < bin_edges[0]) | (D_i > bin_edges[-1])) * 100
        })
    ratio_df = pd.DataFrame(ratio_list)
    print(ratio_df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    
    # ---------------------------------------------------------
    # 4. 可视化
    # ---------------------------------------------------------
    fig = plt.figure(figsize=(18, 12))
    
    # 图 1: 原始 OT 序列走势 (降采样显示以防过密)
    ax1 = plt.subplot(2, 2, 1)
    for name, color in zip(["Train", "Val", "Test"], ["blue", "orange", "green"]):
        seq = raw_splits[name]
        ax1.plot(np.linspace(0, 1, len(seq)), seq, label=name, color=color, alpha=0.7)
    ax1.set_title("OT Sequence Splits")
    ax1.set_xlabel("Relative Time")
    ax1.set_ylabel("OT")
    ax1.legend()
    
    # 图 2: D_i 分布直方图 (密度)
    ax2 = plt.subplot(2, 2, 2)
    for name, color in zip(["Train", "Val", "Test"], ["blue", "orange", "green"]):
        D_i = D_dict[name]
        # 截断极端值以便显示
        limit = np.percentile(D_dict["Train"], 99)
        D_display = D_i[D_i <= limit * 2] 
        ax2.hist(D_display, bins=50, density=True, alpha=0.5, label=name, color=color)
    ax2.axvline(bin_edges[1], color='red', linestyle='--', label='Train Q1/Q2 Boundary')
    ax2.axvline(bin_edges[2], color='red', linestyle='--', label='Train Q2/Q3 Boundary')
    ax2.axvline(bin_edges[3], color='red', linestyle='--', label='Train Q3/Q4 Boundary')
    ax2.set_title("D_i Distribution (Truncated at 2x 99th percentile)")
    ax2.set_xlabel("D_i (Mean Absolute Deviation)")
    ax2.set_ylabel("Density")
    ax2.legend()
    
    # 图 3: D_i 箱线图
    ax3 = plt.subplot(2, 2, 3)
    ax3.boxplot([D_dict["Train"], D_dict["Val"], D_dict["Test"]], 
                tick_labels=["Train", "Val", "Test"], showfliers=False)
    ax3.set_title("D_i Boxplot (Outliers Hidden)")
    ax3.set_ylabel("D_i")
    
    # 图 4: 样本比例堆叠柱状图
    ax4 = plt.subplot(2, 2, 4)
    bottom = np.zeros(3)
    for i in range(n_bins):
        vals = ratio_df[f"Q{i+1} (%)"].values
        ax4.bar(["Train", "Val", "Test"], vals, bottom=bottom, label=f"Q{i+1}", alpha=0.8)
        bottom += vals
    ax4.set_title("D_i Bin Distribution across Splits")
    ax4.set_ylabel("Percentage (%)")
    ax4.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    diagnose_splits()
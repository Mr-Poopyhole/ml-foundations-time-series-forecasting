"""
Anchor 和 Volatility 分组分析脚本
"""
from pathlib import Path

import numpy as np
import pandas as pd

from time_series_forecasting.data import (
    load_dataset,
    get_split_boundaries,
    get_split_starts,
    make_windows,
)
from time_series_forecasting.persistence import load_predictions
from time_series_forecasting.preprocessing import make_delta_data
from time_series_forecasting.analyze import calculate_metrics

def get_anchors(X, Y):
    """
    使用与 Delta 模型相同的函数获取 Anchor
    """
    _, _, anchors = make_delta_data(X, Y)
    return np.asarray(anchors).reshape(-1)

def get_window_std(X):
    """
    计算每个输入窗口的波动率（标准差）
    """
    return np.std(X, axis=1).reshape(-1)

def get_diff_std(X):
    """
    计算每个输入窗口的差分波动率（标准差）
    """
    diff_X = np.diff(X, axis=1)
    return np.std(diff_X, axis=1).reshape(-1)

def analyze_split_2d(
    split_name,
    anchors,
    window_std,
    diff_std,
    y_true,
    y_pred_absolute,
    y_pred_delta,
    anchor_edges,
    volatility_edges,
):
    """按照训练集确定的 Anchor 和 Volatility 二维分组边界进行评估。"""

    anchor_ids = np.digitize(anchors, bins=anchor_edges)
    volatility_ids = np.digitize(window_std, bins=volatility_edges)

    # 构造边界列表，用于输出显示
    anchor_bounds = [-np.inf, *anchor_edges, np.inf]
    vol_bounds = [-np.inf, *volatility_edges, np.inf]
    
    records = []

    # 遍历二维网格 (4x4)
    for i in range(len(anchor_bounds) - 1):
        for j in range(len(vol_bounds) - 1):
            
            # 同时筛选 Anchor 和 Volatility
            mask = (anchor_ids == i) & (volatility_ids == j)
            
            n_samples = int(mask.sum())
            if n_samples == 0:
                continue

            true_group = y_true[mask]
            absolute_group = y_pred_absolute[mask]
            delta_group = y_pred_delta[mask]

            absolute_metrics = calculate_metrics(true_group, absolute_group)
            delta_metrics = calculate_metrics(true_group, delta_group)

            records.append({
                "split": split_name,
                "anchor_bin": f"A{i + 1}",
                "volatility_bin": f"V{j + 1}",
                "n_samples": n_samples,
                "anchor_range": f"[{anchor_bounds[i]:.2f}, {anchor_bounds[i+1]:.2f})",
                "volatility_range": f"[{vol_bounds[j]:.2f}, {vol_bounds[j+1]:.2f})",
                "anchor_mean": anchors[mask].mean(),
                "volatility_mean": window_std[mask].mean(),
                "diff_volatility_mean": diff_std[mask].mean(),
                "absolute_mae": absolute_metrics["mae"],
                "absolute_rmse": absolute_metrics["rmse"],
                "absolute_bias": absolute_metrics["bias"],
                "delta_mae": delta_metrics["mae"],
                "delta_rmse": delta_metrics["rmse"],
                "delta_bias": delta_metrics["bias"],
            })

    return records


def main():

    # ==========================================
    # 1. 路径配置
    # ==========================================
    CURRENT_DIR = Path(__file__).resolve().parent
    ROOT_DIR = CURRENT_DIR.parent.parent

    DATA_PATH = ROOT_DIR / "data" / "raw" / "ETTh1.csv"
    PREDICTIONS_DIR = ROOT_DIR / "results" / "predictions"
    OUTPUT_PATH = (
        ROOT_DIR / "results" / "analysis"
        / "xgboost_volatility_2d_analysis.csv"
    )

    lookback = 168
    horizon = 24

    # ==========================================
    # 2. 数据准备
    # ==========================================
    df = load_dataset(DATA_PATH, "date")
    values = df["OT"].to_numpy()

    train_end, val_end, test_end = get_split_boundaries(len(df))
    train_starts, val_starts, test_starts = get_split_starts(
        train_end, val_end, test_end, lookback, horizon
    )

    X_train, Y_train = make_windows(values, train_starts, lookback, horizon)
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)
    X_test, Y_test = make_windows(values, test_starts, lookback, horizon)

    # ==========================================
    # 3. 获取 Anchor 和 波动率 (Volatility)
    # ==========================================
    anchor_train = get_anchors(X_train, Y_train)
    anchor_val = get_anchors(X_val, Y_val)
    anchor_test = get_anchors(X_test, Y_test)

    vol_train = get_window_std(X_train)
    vol_val = get_window_std(X_val)
    vol_test = get_window_std(X_test)

    diff_vol_train = get_diff_std(X_train)
    diff_vol_val = get_diff_std(X_val)
    diff_vol_test = get_diff_std(X_test)

    # 使用训练集划分 4 个区域（即分为 4 个桶，需要 3 个切分点：25%, 50%, 75%）
    anchor_edges = np.unique(np.quantile(anchor_train, [0.25, 0.50, 0.75]))
    volatility_edges = np.unique(np.quantile(vol_train, [0.25, 0.50, 0.75]))

    print("Training Anchor Boundaries (4 Bins):")
    print(anchor_edges)
    print("Training Volatility Boundaries (4 Bins):")
    print(volatility_edges)

    # 补充Train的二维分布
    print("\n========== 2D Anchor & Volatility Group Analysis (Train) ==========")
    train_records = analyze_split_2d(
        split_name="Train",
        anchors=anchor_train,
        window_std=vol_train,
        diff_std=diff_vol_train,
        y_true=Y_train,
        y_pred_absolute=Y_train,  # 训练集使用真实值作为预测值
        y_pred_delta=Y_train,     # 训练集使用真实值作为预测值
        anchor_edges=anchor_edges,
        volatility_edges=volatility_edges,
    )
    train_results = pd.DataFrame(train_records)
    train_results = train_results.sort_values(by=["split", "anchor_bin", "volatility_bin"]).reset_index(drop=True)
    print(train_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ==========================================
    # 4. 加载预测结果并进行二维分组评估
    # ==========================================
    records = []

    split_configs = [
        ("Validation", X_val, Y_val, anchor_val, vol_val, diff_vol_val, val_starts),
        ("Test", X_test, Y_test, anchor_test, vol_test, diff_vol_test, test_starts),
    ]

    for split_name, X, Y, anchors, vols, diff_vols, starts in split_configs:
        
        # 加载预测数据
        absolute_data = load_predictions(PREDICTIONS_DIR / split_name / "xgboost_absolute.npz")
        delta_data = load_predictions(PREDICTIONS_DIR / split_name / "xgboost_delta.npz")

        # 检查预测结果与窗口对齐
        expected_starts = np.asarray(list(starts))
        np.testing.assert_array_equal(absolute_data["starts"], expected_starts)
        np.testing.assert_array_equal(delta_data["starts"], expected_starts)
        np.testing.assert_allclose(absolute_data["y_true"], Y)
        np.testing.assert_allclose(delta_data["y_true"], Y)

        # 2D 分组评估
        split_records = analyze_split_2d(
            split_name=split_name,
            anchors=anchors,
            window_std=vols,
            diff_std=diff_vols,
            y_true=Y,
            y_pred_absolute=absolute_data["y_pred"],
            y_pred_delta=delta_data["y_pred"],
            anchor_edges=anchor_edges,
            volatility_edges=volatility_edges,
        )
        records.extend(split_records)

    # ==========================================
    # 5. 输出结果
    # ==========================================
    results = pd.DataFrame(records)
    
    # 按 split, anchor_bin, volatility_bin 排序，方便查看
    results = results.sort_values(by=["split", "anchor_bin", "volatility_bin"]).reset_index(drop=True)

    print("\n========== 2D Anchor & Volatility Group Analysis ==========")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)
    print(f"\n分析结果已保存至: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
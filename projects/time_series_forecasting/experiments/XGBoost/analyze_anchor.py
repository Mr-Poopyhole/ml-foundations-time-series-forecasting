"""
anchor 分组分析脚本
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
    使用与 Delta 模型相同的函数获取 Anchor，
    确保分组定义与训练阶段保持一致。
    """
    _, _, anchors = make_delta_data(X, Y)
    return np.asarray(anchors).reshape(-1)


def analyze_split(
    split_name,
    anchors,
    y_true,
    y_pred_absolute,
    y_pred_delta,
    bin_edges,
):
    """按照训练集确定的 Anchor 分组边界进行评估。"""

    group_ids = np.digitize(anchors, bins=bin_edges)

    bounds = [-np.inf, *bin_edges, np.inf]
    records = []

    for i in range(len(bounds) - 1):
        mask = group_ids == i

        if not np.any(mask):
            continue

        true_group = y_true[mask]
        absolute_group = y_pred_absolute[mask]
        delta_group = y_pred_delta[mask]

        absolute_metrics = calculate_metrics(
            true_group, absolute_group
        )
        delta_metrics = calculate_metrics(
            true_group, delta_group
        )

        records.append({
            "split": split_name,
            "anchor_bin": f"B{i + 1}",
            "anchor_range": (
                f"[{bounds[i]:.3f}, {bounds[i + 1]:.3f})"
            ),
            "n_samples": int(mask.sum()),
            "sample_ratio": mask.mean(),
            "anchor_mean": anchors[mask].mean(),
            "target_mean": true_group.mean(),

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
        / "xgboost_anchor_analysis.csv"
    )

    lookback = 168
    horizon = 24

    # ==========================================
    # 2. 数据准备
    # ==========================================

    df = load_dataset(DATA_PATH, "date")
    values = df["OT"].to_numpy()

    train_end, val_end, test_end = (
        get_split_boundaries(len(df))
    )

    train_starts, val_starts, test_starts = (
        get_split_starts(
            train_end,
            val_end,
            test_end,
            lookback,
            horizon,
        )
    )

    X_train, Y_train = make_windows(
        values, train_starts, lookback, horizon
    )

    X_val, Y_val = make_windows(
        values, val_starts, lookback, horizon
    )

    X_test, Y_test = make_windows(
        values, test_starts, lookback, horizon
    )

    # ==========================================
    # 3. 获取 Anchor
    # ==========================================

    anchor_train = get_anchors(X_train, Y_train)
    anchor_val = get_anchors(X_val, Y_val)
    anchor_test = get_anchors(X_test, Y_test)

    # 使用训练集四分位数确定统一分组边界
    bin_edges = np.unique(
        np.quantile(
            anchor_train,
            [0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75]
        )
    )

    print("Training Anchor Quantile Boundaries:")
    print(bin_edges)

    # ==========================================
    # 4. 加载已有预测结果
    # ==========================================

    records = []

    split_configs = [
        (
            "Validation",
            X_val,
            Y_val,
            anchor_val,
            np.asarray(list(val_starts)),
        ),
        (
            "Test",
            X_test,
            Y_test,
            anchor_test,
            np.asarray(list(test_starts)),
        ),
    ]

    for split_name, X, Y, anchors, expected_starts in split_configs:

        absolute_data = load_predictions(
            PREDICTIONS_DIR / split_name
            / "xgboost_absolute.npz"
        )

        delta_data = load_predictions(
            PREDICTIONS_DIR / split_name
            / "xgboost_delta.npz"
        )

        # ======================================
        # 5. 检查预测结果与窗口对齐
        # ======================================

        np.testing.assert_array_equal(
            absolute_data["starts"],
            expected_starts,
        )

        np.testing.assert_array_equal(
            delta_data["starts"],
            expected_starts,
        )

        np.testing.assert_allclose(
            absolute_data["y_true"], Y
        )

        np.testing.assert_allclose(
            delta_data["y_true"], Y
        )

        # ======================================
        # 6. Anchor 分组评估
        # ======================================

        split_records = analyze_split(
            split_name=split_name,
            anchors=anchors,
            y_true=Y,
            y_pred_absolute=absolute_data["y_pred"],
            y_pred_delta=delta_data["y_pred"],
            bin_edges=bin_edges,
        )

        records.extend(split_records)

    # ==========================================
    # 7. 输出结果
    # ==========================================

    results = pd.DataFrame(records)

    print("\n========== Anchor Group Analysis ==========")

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\n分析结果已保存至: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

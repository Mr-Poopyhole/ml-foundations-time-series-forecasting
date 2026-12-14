import numpy as np

def describe_distribution(name, data):
    data = np.asarray(data).reshape(-1)

    quantiles = np.quantile(
        data,
        [0.01, 0.25, 0.50, 0.75, 0.99]
    )

    print(f"\n{name}")
    print(f"Mean: {np.mean(data):.4f}")
    print(f"Std:  {np.std(data):.4f}")
    print(f"Min:  {np.min(data):.4f}")
    print(f"Max:  {np.max(data):.4f}")
    print(f"Quantiles: {quantiles}")

def analyze_prediction_bias(y_true, y_pred, name):
    errors = y_pred - y_true

    print(f"\n{name}")
    print(f"Mean Bias: {np.mean(errors):.6f}")
    print(f"Std of Error: {np.std(errors):.6f}")

    print("Bias by Horizon:")
    print(np.mean(errors, axis=0))

    print("MAE by Horizon:")
    print(np.mean(np.abs(errors), axis=0))

    print("RMSE by Horizon:")
    print(np.sqrt(np.mean(errors ** 2, axis=0)))

def analyze_error_decomposition(y_true, y_pred, name):
    errors = y_pred - y_true

    bias = np.mean(errors, axis=0)
    error_std = np.std(errors, axis=0)

    rmse = np.sqrt(np.mean(errors ** 2, axis=0))

    bias_ratio = bias ** 2 / rmse ** 2
    variance_ratio = error_std ** 2 / rmse ** 2

    print(f"\n{name}")
    print("Bias:", bias)
    print("Error Std:", error_std)
    print("Bias Ratio:", bias_ratio)
    print("Variance Ratio:", variance_ratio)

    assert np.allclose(
        bias_ratio + variance_ratio,
        np.ones_like(bias_ratio),
    )

def calculate_metrics(y_true, y_pred):
    """计算整体 MAE、RMSE 和 Bias。"""
    error = y_pred - y_true

    return {
        "mae": np.mean(np.abs(error)),
        "rmse": np.sqrt(np.mean(error ** 2)),
        "bias": np.mean(error),
    }

def calculate_metrics_by_horizon(y_true, y_pred):
    """计算每个 horizon 的 MAE、RMSE 和 Bias。"""
    error = y_pred - y_true

    mae_by_horizon = np.mean(np.abs(error), axis=0)
    rmse_by_horizon = np.sqrt(np.mean(error ** 2, axis=0))
    bias_by_horizon = np.mean(error, axis=0)

    return {
        "mae": mae_by_horizon,
        "rmse": rmse_by_horizon,
        "bias": bias_by_horizon,
    }
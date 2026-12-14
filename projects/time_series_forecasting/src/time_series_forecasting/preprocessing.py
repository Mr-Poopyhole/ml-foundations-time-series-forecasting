
import numpy as np
from sklearn.preprocessing import StandardScaler


def _validate_2d_array(
    values: np.ndarray,
    name: str,
) -> None:
    """验证输入是否为非空二维 NumPy 数组。"""

    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} 必须是 numpy.ndarray")

    if values.ndim != 2:
        raise ValueError(f"{name} 必须是二维数组")

    if values.size == 0:
        raise ValueError(f"{name} 不能为空数组")


def make_delta_data(
    X: np.ndarray,
    Y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构造 Anchor-based Delta 数据集。

    Args:
        X: 输入窗口，shape = (N, LOOKBACK)
        Y: 输出窗口，shape = (N, HORIZON)

    Returns:
        X_delta: 相对 Anchor 的输入增量
        Y_delta: 相对 Anchor 的目标增量
        anchor: 输入窗口最后一个观测值，shape = (N, 1)
    """

    _validate_2d_array(X, "X")
    _validate_2d_array(Y, "Y")

    if X.shape[0] != Y.shape[0]:
        raise ValueError("X 和 Y 的样本数量必须一致")

    # 获取每个样本的最后一个历史观测值
    anchor = X[:, -1:]

    # 转换为相对 Anchor 的增量
    X_delta = X - anchor
    Y_delta = Y - anchor

    return X_delta, Y_delta, anchor


def inverse_delta_transform(
    Y_delta: np.ndarray,
    anchor: np.ndarray,
) -> np.ndarray:
    """
    将 Delta 预测恢复到原始尺度。

    Args:
        Y_delta: 增量预测，shape = (N, HORIZON)
        anchor: 锚点，shape = (N, 1)

    Returns:
        原始尺度预测，shape = (N, HORIZON)
    """

    _validate_2d_array(Y_delta, "Y_delta")
    _validate_2d_array(anchor, "anchor")

    if anchor.shape[1] != 1:
        raise ValueError("anchor 必须只有一个特征")

    if Y_delta.shape[0] != anchor.shape[0]:
        raise ValueError("Y_delta 和 anchor 的样本数量必须一致")

    return Y_delta + anchor


def inverse_standard_scaler_transform(
    Y_scaled: np.ndarray,
    scaler: StandardScaler,
) -> np.ndarray:
    """
    将单变量标准化数据恢复到原始尺度。

    Args:
        Y_scaled: 标准化数据，shape = (N, HORIZON)
        scaler: 使用单特征数据拟合的 StandardScaler

    Returns:
        原始尺度数据，Shape 与输入一致。
    """

    _validate_2d_array(Y_scaled, "Y_scaled")

    if getattr(scaler, "n_features_in_", None) != 1:
        raise ValueError(
            "scaler 必须已经拟合，且必须使用单特征数据拟合"
        )

    original_shape = Y_scaled.shape

    original_data = scaler.inverse_transform(
        Y_scaled.reshape(-1, 1)
    )

    return original_data.reshape(original_shape)

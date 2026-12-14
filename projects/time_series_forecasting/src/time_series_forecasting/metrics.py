import numpy as np

def mae_rmse_evaluation(
        y_true: np.ndarray, 
        y_pred: np.ndarray
        ) -> tuple[float, float]:
    _validate_prediction_inputs(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return mae, rmse

def mae_rmse_by_horizon_evaluation(
        y_true: np.ndarray, 
        y_pred: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
    """
    计算每个预测步的MAE和RMSE
    :param y_true: 真实值，形状为 (样本数, 预测步数)
    :param y_pred: 预测值，形状为 (样本数, 预测步数)
    :return: 每个预测步的MAE和RMSE
    """
    _validate_prediction_inputs(y_true, y_pred, require_2d=True)
    mae = np.mean(np.abs(y_true - y_pred), axis=0)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    return mae, rmse

def _validate_prediction_inputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    require_2d: bool = False,
) -> None:
    """
    验证预测输入的有效性
    :param y_true: 真实值
    :param y_pred: 预测值
    :param require_2d: 是否要求输入为二维数组
    """
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ValueError("y_true 和 y_pred 必须是 numpy 数组")
    
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 和 y_pred 的形状必须相同，"
                         f"但得到 {y_true.shape} 和 {y_pred.shape}")
    
    if require_2d and (y_true.ndim != 2 or y_pred.ndim != 2):
        raise ValueError("y_true 和 y_pred 必须是二维数组")

    if y_true.size == 0 or y_pred.size == 0:
        raise ValueError("y_true 和 y_pred 不能为空数组")
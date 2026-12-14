import numpy as np
import pytest
from time_series_forecasting.metrics import mae_rmse_evaluation, mae_rmse_by_horizon_evaluation, _validate_prediction_inputs

@pytest.mark.parametrize(
    "y_true, y_pred, expected_mae, expected_rmse",
    [
        # 用例 1: 完美预测 (误差为0)
        (
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.0, 3.0]),
            0.0,
            0.0
        ),
        # 用例 2: 固定偏差 (预测值全部高出 1.0)
        # 误差绝对值 = [1, 1, 1] -> MAE = 1.0
        # 误差平方 = [1, 1, 1] -> MSE = 1.0 -> RMSE = 1.0
        (
            np.array([1.0, 2.0, 3.0]),
            np.array([2.0, 3.0, 4.0]),
            1.0,
            1.0
        ),
        # 用例 3: 混合误差 (包含正负偏差)
        # 真实: [1, 2, 3]
        # 预测: [1, 4, 1]
        # 误差: [0, -2, 2]
        (
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 4.0, 1.0]),
            4.0 / 3.0,
            np.sqrt(8.0 / 3.0)
        ),
        # 用例 4: 多维数组输入 (函数内部使用 np.mean 默认会把所有维度压平计算)
        (
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([[1.0, 2.0], [3.0, 6.0]]),
            0.5, # 误差: [0, 0, 0, 2] -> 2/4 = 0.5
            1.0  # 平方误差: [0, 0, 0, 4] -> 4/4 = 1 -> sqrt(1) = 1
        )
    ]
)
def test_mae_rmse_evaluation(y_true, y_pred, expected_mae, expected_rmse):
    mae, rmse = mae_rmse_evaluation(y_true, y_pred)
    
    # 使用 pytest.approx 避免浮点数精度陷阱
    assert mae == pytest.approx(expected_mae), f"MAE 计算错误: {mae} != {expected_mae}"
    assert rmse == pytest.approx(expected_rmse), f"RMSE 计算错误: {rmse} != {expected_rmse}"


def test_mae_rmse_by_horizon_evaluation():
    # 构造形状为 (样本数=3, 预测步数=2) 的数据
    y_true = np.array([
        [1.0, 10.0],  # 样本 1
        [2.0, 20.0],  # 样本 2
        [3.0, 30.0]   # 样本 3
    ])
    
    y_pred = np.array([
        [1.0, 12.0],  # 样本 1 (步长1误差:0, 步长2误差:2)
        [2.0, 18.0],  # 样本 2 (步长1误差:0, 步长2误差:-2)
        [5.0, 30.0]   # 样本 3 (步长1误差:2, 步长2误差:0)
    ])

    expected_mae = np.array([2.0/3.0, 4.0/3.0])
    expected_rmse = np.array([np.sqrt(4.0/3.0), np.sqrt(8.0/3.0)])

    # 调用函数
    mae, rmse = mae_rmse_by_horizon_evaluation(y_true, y_pred)

    # 1. 检查返回类型和形状
    assert isinstance(mae, np.ndarray)
    assert isinstance(rmse, np.ndarray)
    assert mae.shape == (2,), f"MAE 形状错误，预期 (2,)，实际 {mae.shape}"
    assert rmse.shape == (2,), f"RMSE 形状错误，预期 (2,)，实际 {rmse.shape}"

    # 2. 检查数值 (NumPy 数组可以使用 np.testing.assert_allclose)
    np.testing.assert_allclose(mae, expected_mae, rtol=1e-5, err_msg="按步长 MAE 计算错误")
    np.testing.assert_allclose(rmse, expected_rmse, rtol=1e-5, err_msg="按步长 RMSE 计算错误")

@pytest.mark.parametrize(
    "y_true, y_pred, match_msg",
    [
        # 类型错误: 传入 List 而不是 np.ndarray
        ([1.0, 2.0], np.array([1.0, 2.0]), "必须是 numpy 数组"),
        # 形状不一致
        (np.ones((2, 3)), np.ones((2, 1)), "形状必须相同"),
        # 空数组
        (np.array([]), np.array([]), "不能为空数组"),
    ]
)
def test_validate_prediction_inputs_errors(y_true, y_pred, match_msg):
    """测试底层的校验函数"""
    with pytest.raises(ValueError, match=match_msg):
        _validate_prediction_inputs(y_true, y_pred)


def test_mae_rmse_by_horizon_1d_input():
    """测试按步长评估函数收到一维数组时的异常"""
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.5])
    
    with pytest.raises(ValueError, match="必须是二维数组"):
        mae_rmse_by_horizon_evaluation(y_true, y_pred)
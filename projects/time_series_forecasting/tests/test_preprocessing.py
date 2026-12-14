import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler
from time_series_forecasting.preprocessing import (
    make_delta_data,
    inverse_delta_transform,
    inverse_standard_scaler_transform,
)

# 1. Delta 转换与逆变换能否互相恢复
def test_delta_transform_roundtrip():
    X = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    Y = np.array([[4.0, 5.0], [40.0, 50.0]])

    # 正向转换
    X_delta, Y_delta, anchor = make_delta_data(X, Y)
    
    # 逆转换 Y
    Y_recovered = inverse_delta_transform(Y_delta, anchor)

    # 验证 Y 能否完全恢复（使用 assert_allclose 处理浮点数精度）
    np.testing.assert_allclose(Y_recovered, Y, rtol=1e-5, 
                               err_msg="Delta 逆变换未能恢复原始 Y 数据")


# 2. Anchor 是否严格来自输入窗口最后一个观测值
def test_anchor_extraction():
    X = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    Y = np.array([[4.0, 5.0], [40.0, 50.0]])

    _, _, anchor = make_delta_data(X, Y)
    
    # 预期 anchor 应该是 X 的最后一列，形状为 (2, 1)
    expected_anchor = np.array([[3.0], [30.0]])
    
    np.testing.assert_array_equal(anchor, expected_anchor, 
                                  err_msg="Anchor 提取位置错误，未取到最后一列")
    assert anchor.shape == (2, 1), "Anchor 的形状必须是 (N, 1)"


# 3. 不同样本的 Anchor 是否正确对应
def test_anchor_correspondence():
    X = np.array([
        [50.0, 80.0, 100.0],  # 样本 1
        [120.0, 150.0, 200.0] # 样本 2
    ])
    Y = np.array([
        [110.0, 120.0], # 样本 1 目标
        [210.0, 220.0]  # 样本 2 目标
    ])

    _, Y_delta, anchor = make_delta_data(X, Y)
    
    expected_Y_delta = np.array([[10.0, 20.0], [10.0, 20.0]])
    
    np.testing.assert_allclose(Y_delta, expected_Y_delta)
    
    # 逆变换验证：确保样本 1 用样本 1 的 anchor，样本 2 用样本 2 的 anchor
    Y_recovered = inverse_delta_transform(Y_delta, anchor)
    np.testing.assert_allclose(Y_recovered, Y)


# 4. StandardScaler 逆变换能否恢复原始数据
def test_inverse_standard_scaler_transform():
    # 模拟训练集
    train_values = np.array([
        [10.0], [20.0], [30.0], [40.0]
    ])

    scaler = StandardScaler()
    scaler.fit(train_values)

    # 模拟验证集原始数据
    Y_raw = np.array([
        [15.0, 25.0],
        [35.0, 45.0],
        [12.0, 38.0]
    ])

    # 标准化
    Y_scaled = scaler.transform(
        Y_raw.reshape(-1, 1)
    ).reshape(Y_raw.shape)

    # 逆标准化
    Y_original = inverse_standard_scaler_transform(
        Y_scaled, scaler
    )

    # 验证是否恢复原始数据
    np.testing.assert_allclose(
        Y_original,
        Y_raw,
        rtol=1e-5
    )

    assert Y_original.shape == Y_raw.shape


# 5. 不合法 Shape 是否能够被正确拒绝
# 测试底层验证函数 _validate_2d_array (通过公开函数间接测试)
def test_invalid_shapes_rejection():
    # --- 测试一维数组 ---
    with pytest.raises(ValueError, match="必须是二维数组"):
        make_delta_data(np.array([1, 2, 3]), np.array([[1, 2], [3, 4]]))
        
    # --- 测试空数组 ---
    with pytest.raises(ValueError, match="不能为空数组"):
        make_delta_data(np.array([]).reshape(0, 3), np.array([]).reshape(0, 2))

    # --- 测试样本数不一致 ---
    X_bad = np.ones((3, 2))
    Y_bad = np.ones((2, 2))
    with pytest.raises(ValueError, match="样本数量必须一致"):
        make_delta_data(X_bad, Y_bad)

    # --- 测试 inverse_delta_transform 的 anchor 特征数不是1 ---
    Y_delta = np.ones((3, 2))
    anchor_bad = np.ones((3, 2)) # 应该是 (3, 1)
    with pytest.raises(ValueError, match="anchor 必须只有一个特征"):
        inverse_delta_transform(Y_delta, anchor_bad)

    # --- 测试 inverse_standard_scaler_transform 传入未拟合的 scaler ---
    scaler_unfitted = StandardScaler()
    with pytest.raises(ValueError, match="scaler 必须已经拟合"):
        inverse_standard_scaler_transform(Y_delta, scaler_unfitted)

    # --- 测试传入多特征拟合的 scaler ---
    scaler_multi = StandardScaler()
    scaler_multi.fit(np.ones((10, 2))) # 两列特征
    with pytest.raises(ValueError, match="单特征数据拟合"):
        inverse_standard_scaler_transform(Y_delta, scaler_multi)
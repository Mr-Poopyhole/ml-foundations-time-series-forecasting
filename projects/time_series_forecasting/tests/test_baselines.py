import numpy as np
import pytest
from time_series_forecasting.models.baselines import predict_last_value, predict_seasonal_naive

# ==========================================
# 1. predict_last_value 测试
# ==========================================
def test_predict_last_value_happy_path():
    X = np.array([
        [1.0, 2.0, 3.0],
        [10.0, 20.0, 30.0]
    ])
    horizon = 4
    preds = predict_last_value(X, horizon)
    
    expected = np.array([
        [3.0, 3.0, 3.0, 3.0],
        [30.0, 30.0, 30.0, 30.0]
    ])
    np.testing.assert_array_equal(preds, expected, err_msg="LastValue 预测结果错误")
    assert preds.shape == (2, horizon)

def test_predict_last_value_exceptions():
    X_2d = np.ones((2, 5))
    
    with pytest.raises(TypeError, match="必须是numpy.ndarray"):
        predict_last_value([1.0, 2.0], 3)
        
    with pytest.raises(TypeError, match="必须是整数"):
        predict_last_value(X_2d, 2.5)
        
    with pytest.raises(ValueError, match="必须是二维数组"):
        predict_last_value(np.ones(5), 3)
        
    with pytest.raises(ValueError, match="horizon必须大于0"):
        predict_last_value(X_2d, 0)

# ==========================================
# 2. predict_seasonal_naive 测试
# ==========================================
def test_predict_seasonal_naive_happy_path():
    # season_length=2
    X = np.array([
        [1.0, 2.0, 1.0, 2.0],
        [10.0, 20.0, 10.0, 20.0]
    ])
    horizon = 4
    
    preds = predict_seasonal_naive(X, horizon, season_length=2)
    expected = np.array([
        [1.0, 2.0, 1.0, 2.0],
        [10.0, 20.0, 10.0, 20.0]
    ])
    np.testing.assert_array_equal(preds, expected)

def test_predict_seasonal_naive_partial_season():
    # season_length=3, horizon=5
    X = np.array([[1.0, 2.0, 3.0, 7.0, 8.0, 9.0]])
    horizon = 5
    
    preds = predict_seasonal_naive(X, horizon, season_length=3)
    
    expected = np.array([[7.0, 8.0, 9.0, 7.0, 8.0]])
    np.testing.assert_array_equal(preds, expected)
    assert preds.shape == (1, 5)

def test_predict_seasonal_naive_default_season_length():
    # 默认 season_length=24
    X = np.arange(24).reshape(1, 24) 
    horizon = 3
    
    preds = predict_seasonal_naive(X, horizon) # 不传 season_length
    
    expected = np.array([[0.0, 1.0, 2.0]])
    np.testing.assert_array_equal(preds, expected)

def test_predict_seasonal_naive_exceptions():
    X = np.ones((2, 10))
    
    with pytest.raises(TypeError, match="必须是numpy.ndarray"):
        predict_seasonal_naive([1, 2, 3], 5)
        
    with pytest.raises(TypeError, match="horizon必须是整数"):
        predict_seasonal_naive(X, 5.5)
        
    with pytest.raises(TypeError, match="season_length必须是整数"):
        predict_seasonal_naive(X, 5, season_length=5.5)
        
    with pytest.raises(ValueError, match="必须是二维数组"):
        predict_seasonal_naive(np.ones(10), 5)
        
    with pytest.raises(ValueError, match="长度必须大于等于季节长度"):
        predict_seasonal_naive(X, 5, season_length=12)
        
    with pytest.raises(ValueError, match="horizon必须大于0"):
        predict_seasonal_naive(X, 0, season_length=5)
        
    with pytest.raises(ValueError, match="season_length必须大于0"):
        predict_seasonal_naive(X, 5, season_length=0)
import numpy as np

#LastValue基准
def predict_last_value(
        X: np.ndarray, 
        horizon: int
    ) -> np.ndarray:
    """
    LastValue基准预测
    :param X: 输入窗口
    :param horizon: 预测步数
    :return: 预测值
    """
    if not isinstance(X, np.ndarray):
        raise TypeError("输入窗口X必须是numpy.ndarray")
    if not isinstance(horizon, int):
        raise TypeError("预测步数horizon必须是整数")
    if X.ndim != 2:
        raise ValueError("输入窗口X必须是二维数组")
    if horizon <= 0:
        raise ValueError("预测步数horizon必须大于0")
    

    last_value = X[:, -1:]  # 获取输入窗口的最后一个值
    return np.repeat(last_value, horizon, axis=1)  # 重复最后一个值horizon次作为预测值
    

#SeasonalNaive基准
def predict_seasonal_naive(
        X: np.ndarray, 
        horizon: int, 
        season_length: int = 24
    ) -> np.ndarray:
    """
    SeasonalNaive基准预测
    :param X: 输入窗口
    :param horizon: 预测步数
    :param season_length: 季节长度
    :return: 预测值
    """

    if not isinstance(X, np.ndarray):
        raise TypeError("输入窗口X必须是numpy.ndarray")
    if not isinstance(horizon, int):
        raise TypeError("预测步数horizon必须是整数")
    if not isinstance(season_length, int):
        raise TypeError("季节长度season_length必须是整数")
    
    if X.ndim != 2:
        raise ValueError("输入窗口X必须是二维数组")
    if X.shape[1] < season_length:
        raise ValueError("输入窗口X的长度必须大于等于季节长度season_length")
    
    if horizon <= 0:
        raise ValueError("预测步数horizon必须大于0")
    if season_length <= 0:
        raise ValueError("季节长度season_length必须大于0")

    # 获取输入窗口的最后一个季节的值
    last_season = X[:, -season_length:]  # 获取输入窗口的最后一个季节的值
    # 重复最后一个季节的值以匹配预测步数
    repeats = (horizon + season_length - 1) // season_length  # 计算需要重复的次数，后面会截取前horizon个值
    seasonal_values = np.tile(last_season, (1, repeats))[:, :horizon]  # 重复并截取前horizon个值
    return seasonal_values
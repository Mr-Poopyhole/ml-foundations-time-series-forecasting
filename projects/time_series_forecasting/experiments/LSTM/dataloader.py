from pathlib import Path
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from time_series_forecasting.data import load_dataset, get_split_boundaries, get_split_starts, make_windows
import torch
import numpy as np

def prepare_dataloaders(
        data_path: str | Path,
        lookback: int,
        horizon: int,
        batch_size: int,
        seed: int = 42,
        scaler: StandardScaler | None = None
)-> tuple[DataLoader, DataLoader, DataLoader, StandardScaler, np.ndarray, np.ndarray]:
    """
    准备时间序列数据集，包括训练、验证和测试数据。

    :param data_path: 数据集的路径
    :param lookback: 用于预测的历史时间步数
    :param horizon: 预测的未来时间步数
    :param batch_size: DataLoader 的批量大小
    :param seed: 随机种子
    :param scaler: 标准化器
    :return: 包含训练集 DataLoader、验证集 DataLoader 、测试集 DataLoader 、标准化器的元组和验证集、测试集的起始索引数组
    """
    # 加载数据集
    df = load_dataset(data_path, "date")
    
    # 获取数据集划分边界
    train_end, val_end, test_end = get_split_boundaries(len(df))
    
    # 获取数据集划分起点
    train_starts, val_starts, test_starts = get_split_starts(train_end, val_end, test_end, lookback, horizon)
    
    # 创建训练集、验证集和测试集的窗口
    values = df["OT"].to_numpy()
    X_train, Y_train = make_windows(values, train_starts, lookback, horizon)
    X_val, Y_val = make_windows(values, val_starts, lookback, horizon)
    X_test, Y_test = make_windows(values, test_starts, lookback, horizon)

    # 标准化器
    if scaler is None:
        scaler = StandardScaler()
        train_ot = values[:train_end].reshape(-1, 1)  # 调整形状为 (n_samples, n_features)
        scaler.fit(train_ot)  # 使用训练集的输出进行拟合
    else:
        if not hasattr(scaler, "mean_"):
            raise ValueError("scaler 必须已经拟合")

        if scaler.n_features_in_ != 1:
            raise ValueError("scaler 必须使用单特征数据拟合")

    
    #标准化X，Y
    X_train_scaled = scaler.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
    Y_train_scaled = scaler.transform(Y_train.reshape(-1, 1)).reshape(Y_train.shape)
    X_val_scaled = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)
    Y_val_scaled = scaler.transform(Y_val.reshape(-1, 1)).reshape(Y_val.shape)
    X_test_scaled = scaler.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)
    Y_test_scaled = scaler.transform(Y_test.reshape(-1, 1)).reshape(Y_test.shape)

    #转化为PyTorch Tensor
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    Y_train_tensor = torch.tensor(Y_train_scaled, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
    Y_val_tensor = torch.tensor(Y_val_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    Y_test_tensor = torch.tensor(Y_test_scaled, dtype=torch.float32)

    #将X转化为三维张量 (batch_size, seq_len, input_size)
    X_train_tensor = X_train_tensor.unsqueeze(-1)  # 添加一个维度作为输入
    X_val_tensor = X_val_tensor.unsqueeze(-1)  # 添加一个维度作为输入
    X_test_tensor = X_test_tensor.unsqueeze(-1)  # 添加一个维度作为输入
    
    #创建TensorDataset
    train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, Y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, Y_test_tensor)

    #设置随机种子以确保可重复性
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    
    #创建DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=train_generator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, scaler, np.asarray(list(val_starts)), np.asarray(list(test_starts))
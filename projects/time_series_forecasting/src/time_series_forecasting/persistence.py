from pathlib import Path
from typing import Any
import torch
import joblib
import numpy as np
def save_joblib_model(
        model: Any, 
        path: str | Path
    ) -> Path:
    """
    将模型保存为 Joblib 文件。
    :param model: 模型对象
    :param path: 保存路径
    :return: 保存的文件路径
    """
    path = Path(path)
    #如果路径不存在自动创建父目录
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path

def load_joblib_model(
        path: str | Path
    ) -> Any:
    """
    从 Joblib 文件中加载模型。
    :param path: 模型文件的路径
    :return: 加载的模型对象
    """
    path = Path(path)
    #如果路径不存在，抛出异常
    if not path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {path}")
    return joblib.load(path)

def save_torch_checkpoint(
        checkpoint:dict,
        path: str | Path,
    )->Path:
    """
    将 PyTorch 模型检查点保存为文件。
    :param checkpoint: 包含模型状态字典和其他信息的字典
    :param path: 保存路径
    :return: 保存的文件路径
    """
    path = Path(path)
    #如果路径不存在自动创建父目录
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path

def load_torch_checkpoint(
        path: str | Path,
        map_location: str | torch.device = "cpu",
    )->dict:
    """
    从文件中加载 PyTorch 模型检查点。
    :param path: 模型检查点文件的路径
    :param map_location: 指定加载模型的设备
    :return: 加载的检查点字典
    """
    path = Path(path)
    #如果路径不存在，抛出异常
    if not path.is_file():
        raise FileNotFoundError(f"模型检查点文件不存在: {path}")
    return torch.load(path, map_location=map_location, weights_only=True)

def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    starts: np.ndarray,
    path: str | Path,
) -> Path:
    """
    将预测结果保存为压缩的 NumPy 文件。
    :param y_true: 真实值，shape = (N, HORIZON)
    :param y_pred: 预测值，shape = (N, HORIZON)
    :param starts: 每个样本的起点索引，shape = (N,)
    :param path: 保存路径
    :return: 保存的文件路径
    """
    # 1. 类型检查
    for name, arr in [("y_true", y_true), ("y_pred", y_pred), ("starts", starts)]:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} 必须是 numpy.ndarray")
        if arr.ndim == 0:
            raise ValueError(f"{name} 不能是标量")

    # 2. 形状检查
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 和 y_pred 的形状不一致: {y_true.shape} vs {y_pred.shape}")
    if y_true.shape[0] != starts.shape[0]:
        raise ValueError(f"starts 和 y_true 的样本数量不一致: {starts.shape[0]} vs {y_true.shape[0]}")
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("y_true 和 y_pred 必须是二维数组")
    if starts.ndim != 1:
        raise ValueError("starts 必须是一维数组")

    # 3. 路径处理
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
        
    # 4. 保存
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        y_true=y_true,
        y_pred=y_pred,
        starts=starts
    )
    return path

def load_predictions(
        path: str | Path
) ->dict[str, np.ndarray]:
    """
    从文件中加载预测结果。
    :param path: 预测结果文件的路径
    :return: 包含 y_true, y_pred 和 starts 的字典
    """
    path = Path(path)
    #如果路径不存在，抛出异常
    if not path.is_file():
        raise FileNotFoundError(f"预测结果文件不存在: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {
            "y_true": data["y_true"],
            "y_pred": data["y_pred"],
            "starts": data["starts"]
        }
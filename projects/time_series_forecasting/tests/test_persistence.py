import pytest
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from time_series_forecasting.persistence import save_joblib_model, load_joblib_model

# 辅助函数：生成一个训练好的线性回归模型
def _get_trained_model() -> LinearRegression:
    # 构造简单的线性关系: y = 2x + 1
    X_train = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_train = np.array([3.0, 5.0, 7.0, 9.0])
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

# ==========================================
# 1. 正常保存与加载测试
# ==========================================
def test_save_and_load_sklearn_model(tmp_path):
    # 1. 准备数据
    original_model = _get_trained_model()
    model_path = tmp_path / "linear_regression.joblib"
    
    # 记录一个预测值作为基准，用于后续验证模型权重是否被完美保存
    test_input = np.array([[10.0]])
    expected_prediction = original_model.predict(test_input)[0]
    
    # 2. 保存模型
    saved_path = save_joblib_model(original_model, model_path)
    
    # 断言：路径正确且文件已生成
    assert isinstance(saved_path, Path)
    assert saved_path.exists(), "模型文件未能成功创建"
    
    # 3. 加载模型
    loaded_model = load_joblib_model(saved_path)
    
    # 4. 验证加载的模型
    assert isinstance(loaded_model, LinearRegression), "加载的对象不是 LinearRegression"
    
    # 核心验证：用加载后的模型进行预测，看结果是否与原始模型一致
    np.testing.assert_allclose(
        loaded_model.predict(test_input),
        original_model.predict(test_input),
        rtol=1e-5,
        atol=1e-8
    )


# ==========================================
# 2. 自动创建多级目录测试
# ==========================================
def test_save_sklearn_model_creates_directories(tmp_path):
    model = _get_trained_model()
    
    # 构造深层嵌套路径
    nested_dir = tmp_path / "models" / "regression" / "v1"
    model_path = nested_dir / "lr_model.joblib"
    
    assert not nested_dir.exists(), "测试前提失败：目标目录已存在"
    
    # 保存模型
    saved_path = save_joblib_model(model, model_path)
    
    # 验证目录被创建
    assert nested_dir.exists(), "多级父目录未能自动创建"
    assert saved_path.exists(), "模型文件未能成功写入嵌套目录"
    
    # 验证在深层目录下的模型依然能被正常加载
    loaded_model = load_joblib_model(saved_path)
    assert isinstance(loaded_model, LinearRegression)


# ==========================================
# 3. 加载不存在文件的异常测试
# ==========================================
def test_load_sklearn_model_file_not_found(tmp_path):
    # 指定一个根本没有被创建的文件
    missing_file_path = tmp_path / "missing_model.joblib"
    
    # 断言抛出 FileNotFoundError
    with pytest.raises(FileNotFoundError, match="模型文件不存在"):
        load_joblib_model(missing_file_path)


""""""

import pytest
import torch
from time_series_forecasting.persistence import save_torch_checkpoint, load_torch_checkpoint

# ==========================================
# 1. 正常保存与加载测试
# ==========================================
def test_save_and_load_torch_checkpoint_with_linear_model(tmp_path):
    # 1. 构造真实的 PyTorch 模型和 Checkpoint
    torch.manual_seed(42) 
    model = torch.nn.Linear(3, 2)
    
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_size": 3,
            "output_size": 2,
        },
        "epoch": 10,
        "best_val_loss": 0.05,
    }
    
    checkpoint_path = tmp_path / "linear_model_checkpoint.pt"

    # 2. 保存 Checkpoint
    saved_path = save_torch_checkpoint(checkpoint, checkpoint_path)
    assert saved_path.is_file(), "Checkpoint 文件未能成功保存"

    # 3. 加载 Checkpoint
    loaded_checkpoint = load_torch_checkpoint(saved_path)


    # 检查字典字段完整性
    expected_keys = {"model_state_dict", "model_config", "epoch", "best_val_loss"}
    assert set(loaded_checkpoint.keys()) == expected_keys, \
        f"字典字段缺失或多余，预期 {expected_keys}，实际 {set(loaded_checkpoint.keys())}"

    # 检查 Epoch 和 Loss 是否一致
    assert loaded_checkpoint["epoch"] == 10, "Epoch 不一致"
    assert loaded_checkpoint["best_val_loss"] == pytest.approx(0.05), "Loss 不一致"

    # 检查配置 (Config) 是否一致
    assert loaded_checkpoint["model_config"] == {
        "input_size": 3,
        "output_size": 2,
    }, "模型配置字典不一致"

    # 检查模型参数是否一致
    loaded_state_dict = loaded_checkpoint["model_state_dict"]
    original_state_dict = checkpoint["model_state_dict"]

    # 检查 state_dict 的键是否一致
    assert loaded_state_dict.keys() == original_state_dict.keys(), "模型参数键名不一致"

    # 逐层比对 Tensor 的值
    for key in original_state_dict:
        torch.testing.assert_close(
            loaded_state_dict[key], 
            original_state_dict[key],
            msg=f"模型参数 {key} 的数值不一致"
        )

    # 实例化一个新模型，加载 state_dict，验证预测结果是否一致
    new_model = torch.nn.Linear(3, 2)
    new_model.load_state_dict(loaded_state_dict)
    
    dummy_input = torch.randn(1, 3)
    original_output = model(dummy_input)
    loaded_output = new_model(dummy_input)
    
    torch.testing.assert_close(original_output, loaded_output, msg="加载后的模型预测结果与原模型不一致")

# ==========================================
# 2. 文件不存在异常测试
# ==========================================
def test_load_torch_checkpoint_file_not_found(tmp_path):
    # 指定一个不存在的文件
    missing_file_path = tmp_path / "non_existent_model.pt"

    # 断言抛出 FileNotFoundError，并匹配特定的错误信息
    with pytest.raises(FileNotFoundError, match="模型检查点文件不存在"):
        load_torch_checkpoint(missing_file_path)

# ==========================================
# 3. 自动创建多级目录测试
# ==========================================
def test_save_torch_checkpoint_creates_directories(tmp_path):
    checkpoint = {
        "epoch": 1,
        "best_val_loss": 0.1,
    }

    checkpoint_path = (
        tmp_path / "models" / "lstm" / "v1" / "best.pt"
    )

    saved_path = save_torch_checkpoint(
        checkpoint,
        checkpoint_path
    )

    assert saved_path.is_file()

from time_series_forecasting.persistence import save_predictions, load_predictions
# 辅助函数：生成标准的测试数组
def create_dummy_arrays():
    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.1, 2.1], [3.1, 4.1]])
    starts = np.array([0, 1])
    return y_true, y_pred, starts

# ==========================================
# 1. 正常保存与加载，验证三个数组一致
# ==========================================
def test_save_and_load_predictions(tmp_path):
    y_true, y_pred, starts = create_dummy_arrays()
    save_path = tmp_path / "preds.npz"

    # 保存
    saved_path = save_predictions(y_true, y_pred, starts, save_path)
    assert saved_path.is_file(), "预测结果文件未能成功保存"

    # 加载
    loaded_data = load_predictions(saved_path)

    # 验证字典键完整
    assert set(loaded_data.keys()) == {"y_true", "y_pred", "starts"}

    # 验证三个数组数值完全一致
    np.testing.assert_array_equal(loaded_data["y_true"], y_true, err_msg="y_true 数组不一致")
    np.testing.assert_array_equal(loaded_data["y_pred"], y_pred, err_msg="y_pred 数组不一致")
    np.testing.assert_array_equal(loaded_data["starts"], starts, err_msg="starts 数组不一致")


# ==========================================
# 2. 自动创建多级目录
# ==========================================
def test_save_predictions_creates_directories(tmp_path):
    y_true, y_pred, starts = create_dummy_arrays()
    # 构造多层嵌套的路径
    nested_path = tmp_path / "results" / "exp_01" / "preds.npz"
    
    assert not nested_path.parent.exists(), "测试前提：目录已存在"

    save_predictions(y_true, y_pred, starts, nested_path)
    
    assert nested_path.parent.exists(), "多级父目录未能自动创建"
    assert nested_path.is_file()


# ==========================================
# 3. 文件不存在时抛出 FileNotFoundError
# ==========================================
def test_load_predictions_file_not_found(tmp_path):
    missing_path = tmp_path / "missing.npz"
    
    with pytest.raises(FileNotFoundError, match="预测结果文件不存在"):
        load_predictions(missing_path)


# ==========================================
# 4. y_true 和 y_pred 形状不一致时抛出 ValueError
# ==========================================
def test_save_predictions_shape_mismatch():
    y_true = np.ones((10, 24))
    y_pred = np.ones((10, 12)) # 步长维度不一致
    starts = np.arange(10)
    
    with pytest.raises(ValueError, match="不一致"):
        save_predictions(y_true, y_pred, starts, "dummy.npz")


# ==========================================
# 5. starts 长度不匹配时抛出 ValueError
# ==========================================
def test_save_predictions_starts_length_mismatch():
    y_true = np.ones((10, 24))
    y_pred = np.ones((10, 24))
    starts = np.arange(5) # 长度不一致
    
    with pytest.raises(ValueError, match="starts 和 y_true 的样本数量不一致"):
        save_predictions(y_true, y_pred, starts, "dummy.npz")
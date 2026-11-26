from sklearn.preprocessing import StandardScaler
from exp_1_split import LOOKBACK, HORIZON, Y_val, X_val, X_train, Y_train, train_end, df
import torch
from torch.utils.data import TensorDataset, DataLoader

BATCH_SIZE = 64

scaler = StandardScaler()
train_ot = df["OT"].iloc[:train_end].to_numpy()

#调整train_ot形状为（n_samples, n_features）以适应StandardScaler
train_ot = train_ot.reshape(-1, 1)
scaler.fit(train_ot)

#标准化X，Y
X_train_scaled = scaler.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
Y_train_scaled = scaler.transform(Y_train.reshape(-1, 1)).reshape(Y_train.shape)

X_val_scaled = scaler.transform(X_val.reshape(-1, 1)).reshape(X_val.shape)
Y_val_scaled = scaler.transform(Y_val.reshape(-1, 1)).reshape(Y_val.shape)

#转化为PyTorch Tensor
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
Y_train_tensor = torch.tensor(Y_train_scaled, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32)
Y_val_tensor = torch.tensor(Y_val_scaled, dtype=torch.float32)

#将X转化为三维张量 (batch_size, seq_len, input_size)
X_train_tensor = X_train_tensor.unsqueeze(-1)  # 添加一个维度作为输入
X_val_tensor = X_val_tensor.unsqueeze(-1)  # 添加一个维度作为输入

#创建TensorDataset和DataLoader
train_dataset = TensorDataset(X_train_tensor, Y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, Y_val_tensor)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)


print(X_train_tensor.shape, Y_train_tensor.shape)
print(X_val_tensor.shape, Y_val_tensor.shape)

"""
#检查
assert X_train_tensor.shape == (12003, 168, 1)
assert Y_train_tensor.shape == (12003, 24)

assert X_val_tensor.shape == (2590, 168, 1)
assert Y_val_tensor.shape == (2590, 24)

print("Scaler mean:", scaler.mean_)
print("Scaler scale:", scaler.scale_)
"""

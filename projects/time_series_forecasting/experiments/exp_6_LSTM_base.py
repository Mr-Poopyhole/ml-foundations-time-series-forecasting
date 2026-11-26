from exp_5_dataloader import train_loader, val_loader
import time
import torch.nn as nn
import torch
from pathlib import Path

#设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用的设备: {device}")

#固定随机种子
import numpy as np
import random

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)



#定义LSTM模型
class LSTMForecaster(nn.Module):
    def __init__(self, input_size = 1, hidden_size = 64, output_size = 24, num_layers = 1):
        super(LSTMForecaster, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch_size, seq_len, input_size)
        out, (h_n, c_n) = self.lstm(x)

        # 取最后一个时间步的输出
        out = out[:, -1, :]  # (batch_size, hidden_size)

        # 通过全连接层得到最终输出
        out = self.fc(out)  # (batch_size, output_size)
        return out


model_lstm = LSTMForecaster(input_size=1, hidden_size=64, output_size=24, num_layers=1).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model_lstm.parameters(), lr=0.001)

x_batch, y_batch = next(iter(train_loader))

"""
完整训练循环
"""
# 设定训练轮数
num_epochs = 50  
train_losses = []
val_losses = []

#记录最佳LOSS
best_val_loss = float('inf')
best_epoch = -1

# --- 路径配置 ---
# 获取当前工作目录下的 results 文件夹
RESULTS_DIR = Path.cwd() / "projects" / "time_series_forecasting" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True) 

# 最终的 checkpoint 文件绝对路径
CHECKPOINT_PATH = RESULTS_DIR / "lstm_best.pt"
print(f"Checkpoint 将保存在: {CHECKPOINT_PATH}")

print("开始训练...")
for epoch in range(num_epochs):  
    # ==================== 训练阶段 ====================
    # 记录训练开始时间
    epoch_start_time = time.time()
    # 切换到训练模式
    model_lstm.train()  
    train_loss_sum = 0.0
    
    for x_batch, y_batch in train_loader:
        # 将数据移到设备上
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        # 标准训练 5 步
        optimizer.zero_grad()
        y_pred = model_lstm(x_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
        # 乘以 batch_size 用于计算加权平均
        train_loss_sum += loss.item() * x_batch.size(0) 
        
    avg_train_loss = train_loss_sum / len(train_loader.dataset)
    train_losses.append(avg_train_loss)

    # ==================== 验证阶段 ====================
    # 记录验证开始时间
    epoch_val_start_time = time.time()
    # 切换到评估模式 (关闭 Dropout 等)
    model_lstm.eval() 
    val_loss_sum = 0.0
    
    # 验证阶段不需要计算梯度，节省显存和加速
    with torch.no_grad():
        for x_val, y_val in val_loader:
            x_val, y_val = x_val.to(device), y_val.to(device)
                
            y_val_pred = model_lstm(x_val)
            val_loss = criterion(y_val_pred, y_val)


            val_loss_sum += val_loss.item() * x_val.size(0)
            
    avg_val_loss = val_loss_sum / len(val_loader.dataset)
    if(avg_val_loss < best_val_loss):
        best_val_loss = avg_val_loss
        best_epoch = epoch + 1  
        # 保存模型
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model_lstm.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
    
        }
        torch.save(checkpoint, CHECKPOINT_PATH)
        print(f"Epoch [{epoch+1:03d}] - 发现最佳模型! Val Loss: {best_val_loss:.6f}。Checkpoint 已保存。")

    
    val_losses.append(avg_val_loss)

    # ==================== 打印日志 ====================
    # 记录每个 epoch 的总时间
    epoch_time = time.time() - epoch_start_time
    print(f"Epoch [{epoch+1:03d}/{num_epochs}] | "
          f"Train Loss: {avg_train_loss:.6f} | "
          f"Val Loss: {avg_val_loss:.6f} | "
          f"Time: {epoch_time:.2f}s")

print("训练完成！")
print(f"最佳验证损失出现在第 {best_epoch} 轮，损失为 {best_val_loss:.6f}")

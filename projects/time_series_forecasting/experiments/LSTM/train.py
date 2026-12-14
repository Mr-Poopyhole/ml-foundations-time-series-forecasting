import torch
import random
import time
import numpy as np
from pathlib import Path
from time_series_forecasting.persistence import save_torch_checkpoint, save_joblib_model
from time_series_forecasting.models.lstm import LSTMForecaster
from dataloader import prepare_dataloaders

def main():
    
    # --- 设置设备 && 固定随机种子 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的设备: {device}")

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # --- 路径设置 ---
    CURRENT_DIR = Path(__file__).resolve().parent
    DATA_PATH = CURRENT_DIR.parent.parent / "data" / "raw" / "ETTh1.csv"
    SCALER_PATH = CURRENT_DIR.parent.parent / "results" / "checkpoints" / "lstm" / "lstm_scaler.joblib"
    CHECKPOINT_PATH = CURRENT_DIR.parent.parent / "results" / "checkpoints" / "lstm" / "lstm_best.pt"

    # --- 数据准备 ---
    train_loader, val_loader, _, scaler, _ , _ = prepare_dataloaders(
        data_path=DATA_PATH,
        lookback=168,
        horizon=24,
        batch_size=64,
        seed=SEED,
        scaler=None
    )
    save_joblib_model(scaler, SCALER_PATH)
    print(f"数据准备完成，标准化器已保存到: {SCALER_PATH}")

    # --- 模型配置 ---
    model_config = {
        "input_size": 1,
        "hidden_size": 64, 
        "num_layers": 1,
        "output_size": 24,
    }

    model_lstm = LSTMForecaster(
        **model_config
    ).to(device)
    
    # --- 实验设置 ---
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model_lstm.parameters(), lr=0.001)
    num_epochs = 50  
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_epoch = -1
    
    # --- 训练模型 ---
    print("开始训练...")
    for epoch in range(num_epochs):  
        
        
        # ==================== 训练阶段 ====================
        # 切换到训练模式
        model_lstm.train()  
        train_loss_sum = 0.0
        epoch_start_time = time.time()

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
        # 切换到评估模式 (关闭 Dropout 等)
        model_lstm.eval() 
        val_loss_sum = 0.0
    
        # 验证阶段不需要计算梯度，节省显存和加速
        with torch.no_grad():
            for x_val, y_val in val_loader:
                
                # 将数据移到设备上
                x_val, y_val = x_val.to(device), y_val.to(device)
                
                # 计算验证损失
                y_val_pred = model_lstm(x_val)
                val_loss = criterion(y_val_pred, y_val)
                val_loss_sum += val_loss.item() * x_val.size(0)     
        # 计算平均验证损失
        avg_val_loss = val_loss_sum / len(val_loader.dataset)
        val_losses.append(avg_val_loss)


        # ==================== 保存最佳模型 ====================
        # 如果当前验证损失优于最佳验证损失，则保存模型    
        if(avg_val_loss < best_val_loss):
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1  
                
            # 保存模型
            checkpoint = {
                "model_state_dict": model_lstm.state_dict(),
                "model_config": model_config,
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_val_loss": best_val_loss,
            }
            save_torch_checkpoint(checkpoint, CHECKPOINT_PATH)
            print(f"Epoch [{epoch+1:03d}] - 发现最佳模型! Val Loss: {best_val_loss:.6f}。Checkpoint 已保存。")    
            

        # ==================== 打印日志 ====================
        # 记录每个 epoch 的总时间
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch [{epoch+1:03d}/{num_epochs}] | "
            f"Train Loss: {avg_train_loss:.6f} | "
            f"Val Loss: {avg_val_loss:.6f} | "
            f"Time: {epoch_time:.2f}s")

    print("训练完成！")
    print(f"最佳验证损失出现在第 {best_epoch} 轮，损失为 {best_val_loss:.6f}")
    print(f"最佳模型已保存在: {CHECKPOINT_PATH}")

if __name__ == "__main__":
    main()
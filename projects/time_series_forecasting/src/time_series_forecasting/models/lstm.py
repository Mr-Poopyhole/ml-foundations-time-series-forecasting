import torch
import torch.nn as nn

class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_size: int = 1,        # 输入特征维度 
        hidden_size: int = 64,      # 隐藏层维度
        num_layers: int = 1,        # LSTM 堆叠层数
        output_size: int = 24,      # 预测步长 (Horizon)
        dropout: float = 0.0,       # Dropout 概率
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # 定义 LSTM 层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True, # 要求输入形状为 (batch, seq, feature)
            dropout=dropout if num_layers > 1 else 0.0, # PyTorch 要求层数>1才生效

        )
        
        # 定义输出映射层
        # 如果是双向，隐藏状态维度要乘2，但这里我们先定义为单向 LSTM
        lstm_out_dim = hidden_size
        self.fc = nn.Linear(lstm_out_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, lookback, input_size)
        
        # out shape: (batch_size, lookback, hidden_size * num_directions)
        # h_n, c_n shape: (num_layers * num_directions, batch_size, hidden_size)
        out, (h_n, c_n) = self.lstm(x)
        
        # 取最后一个时间步的输出作为预测依据
        # out[:, -1, :] 形状为 (batch_size, lstm_out_dim)
        last_step_out = out[:, -1, :]
        
        # 映射到预测步长
        preds = self.fc(last_step_out) # shape: (batch_size, output_size)
        return preds


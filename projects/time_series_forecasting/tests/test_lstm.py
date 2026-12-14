from time_series_forecasting.models.lstm import LSTMForecaster
import torch
import torch.nn as nn

model = LSTMForecaster(input_size=1, hidden_size=64, output_size=24, num_layers=1)
x = torch.randn(32, 168, 1)
y = model(x)

output_shape = y.shape
print("Output shape:", output_shape)  # Expected: (32, 24)
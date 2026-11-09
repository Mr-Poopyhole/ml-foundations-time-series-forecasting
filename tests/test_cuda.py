import torch

assert torch.cuda.is_available(), "CUDA is unavailable!"

device = torch.device("cuda")

a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

c = torch.matmul(a, b)

torch.cuda.synchronize()

print("GPU:", torch.cuda.get_device_name(0))
print("Device:", c.device)
print("Output shape:", c.shape)
print("Output mean:", c.mean().item())

print(
    "Allocated memory:",
    round(torch.cuda.memory_allocated() / 1024**3, 3),
    "GB"
)

assert c.device.type == "cuda"
print("GPU TEST PASSED!")

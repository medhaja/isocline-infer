
import torch

print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("cuDNN:", torch.backends.cudnn.version())

device = torch.cuda.get_device_properties(0)

print("\n--- GPU properties ---")
print(device)

print("GPU:", device.name)
print("Compute capability:", device.major, device.minor)
print("SM count:", device.multi_processor_count)
print("VRAM GiB:", device.total_memory / 1024**3)

print("\n--- Backend configuration ---")

print(torch.__config__.show())

print(
    "TF32 matmul:",
    torch.backends.cuda.matmul.allow_tf32
)

print(
    "BF16 supported:",
    torch.cuda.is_bf16_supported()
)

print("\n--- Memory ---")

free, total = torch.cuda.mem_get_info()

print("Free VRAM MiB:", free / 1024**2)
print("Total VRAM MiB:", total / 1024**2)

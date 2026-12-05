import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():

    device = torch.cuda.get_device_properties(0)

    print("GPU:", device.name)
    print("Compute capability:", device.major, device.minor)
    print("VRAM:", device.total_memory / 1024**3, "GiB")

    x = torch.randn(1024, 1024, device="cuda")
    y = torch.randn(1024, 1024, device="cuda")

    z = x @ y

    torch.cuda.synchronize()

    print("Matrix multiplication:", z.shape)
    print("GPU test passed")
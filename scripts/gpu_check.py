"""Quick sanity check: PyTorch ROCm sees the GPU and runs fast. Run: .venv/bin/python scripts/gpu_check.py"""
import time
import torch

print("torch", torch.__version__, "| HIP", torch.version.hip)
assert torch.cuda.is_available(), "GPU not visible to PyTorch"
p = torch.cuda.get_device_properties(0)
print(f"{p.gcnArchName} | {p.total_memory / 2**30:.1f} GiB VRAM")

a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
b = torch.randn_like(a)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
n, t = 20, time.time()
for _ in range(n):
    a @ b
torch.cuda.synchronize()
print(f"bf16 matmul: {2 * 8192**3 * n / (time.time() - t) / 1e12:.1f} TFLOPS")

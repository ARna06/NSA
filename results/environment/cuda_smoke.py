import json

import torch


def mib(value: int) -> float:
    return value / (1024**2)


assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
assert torch.cuda.device_count() == 1, "CUDA_VISIBLE_DEVICES must expose only device 0"

device = torch.device("cuda:0")
torch.cuda.set_device(device)
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats(device)

a = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16, requires_grad=True)
b = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16, requires_grad=True)
c = a @ b
torch.cuda.synchronize(device)
allocated_after_matmul = torch.cuda.memory_allocated(device)

loss = c.float().square().mean()
loss.backward()
torch.cuda.synchronize(device)

assert a.grad is not None and b.grad is not None
assert torch.isfinite(c).all()
assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()

properties = torch.cuda.get_device_properties(device)
result = {
    "torch_version": torch.__version__,
    "torch_cuda_version": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "visible_device_count": torch.cuda.device_count(),
    "device_name": torch.cuda.get_device_name(device),
    "compute_capability": list(torch.cuda.get_device_capability(device)),
    "total_memory_mib": round(mib(properties.total_memory), 2),
    "dtype": str(c.dtype),
    "shape": list(c.shape),
    "loss": loss.item(),
    "gradients_ok": True,
    "allocated_after_matmul_mib": round(mib(allocated_after_matmul), 2),
    "allocated_after_backward_mib": round(mib(torch.cuda.memory_allocated(device)), 2),
    "peak_allocated_mib": round(mib(torch.cuda.max_memory_allocated(device)), 2),
    "reserved_after_backward_mib": round(mib(torch.cuda.memory_reserved(device)), 2),
    "peak_reserved_mib": round(mib(torch.cuda.max_memory_reserved(device)), 2),
}
print(json.dumps(result, indent=2, sort_keys=True))

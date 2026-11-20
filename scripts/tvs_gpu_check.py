"""Check the GPU stack (torch CUDA, Warp, MuJoCo) used by the mjwarp runs. Usage: python scripts/tvs_gpu_check.py"""
import torch, warp as wp, mujoco, mujoco_warp
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("arch list", torch.cuda.get_arch_list())
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
x = torch.randn(2048, 2048, device="cuda"); print("matmul ok", float((x @ x).sum().isfinite()))
wp.init(); print("warp", wp.__version__, "devices", wp.get_cuda_devices())
print("mujoco", mujoco.__version__)

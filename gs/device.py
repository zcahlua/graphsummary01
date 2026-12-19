"""仅在明确请求 check 或训练时初始化 CUDA。多卡环境必须先选择一张。"""
import os
import sys
from pathlib import Path
from .io_utils import exclusive


def probe():
    import numpy as np
    import torch
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and (not mask.strip() or "," in mask):
        raise RuntimeError("请在启动前用 CUDA_VISIBLE_DEVICES 只暴露分配给你的单张 5090")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("应恰好可见 1 张 CUDA 卡，请检查驱动、PyTorch 版本及 GPU 掩码")
    props = torch.cuda.get_device_properties(0)
    caps = torch.cuda.get_device_capability(0)
    if "5090" not in props.name or caps != (12, 0):
        raise RuntimeError(f"目标为 RTX 5090 (sm_120)，实际为 {props.name} {caps}")
    if "sm_120" not in torch.cuda.get_arch_list():
        raise RuntimeError("当前 PyTorch 未包含 sm_120，请检查 CUDA 12.8 版安装说明")
    return dict(device=props.name, capability=list(caps), cuda=torch.version.cuda,
                torch=str(torch.__version__), python=sys.version.split()[0], numpy=np.__version__,
                visible=mask, logical_device="cuda:0", memory_mib=props.total_memory//2**20,
                uuid=str(getattr(props,"uuid","unknown")))


def gpu_lock():
    # Linux 同一主机、同一用户的本包训练共用锁。调度器仍负责实际分配硬件。
    return exclusive(Path("/tmp") / f"graphsummary5090-{os.getuid()}.lock")


def training_setup():
    import torch
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":16:8", ":4096:8"):
        raise RuntimeError("确定性训练需要 CUBLAS_WORKSPACE_CONFIG=:4096:8 或 :16:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

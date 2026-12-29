"""tilelang implementation for ``rms_norm``."""

import torch

from ._runtime import is_available


def rms_norm(input: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Run a standalone TileLang RMSNorm program on an Ascend NPU."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang RMSNorm require an Ascend NPU")
    if not is_available(input.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if input.ndim < 1 or input.numel() == 0:
        raise ValueError("input must have a non-empty last dimension")
    if weight.ndim != 1 or weight.numel() != input.shape[-1]:
        raise ValueError("weight must match the input last dimension")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    if weight.dtype != input.dtype or weight.device != input.device:
        raise ValueError("weight must match input dtype and device")
    from .runtime import launch_rms_norm

    return launch_rms_norm(input, weight, epsilon)


__all__ = ["rms_norm"]

"""tilelang implementation for ``rms_norm``."""

import torch

from ._runtime import is_available


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Run a standalone TileLang RMSNorm program on an Ascend NPU."""
    if x.device.type != "npu":
        raise RuntimeError("TileLang RMSNorm require an Ascend NPU")
    if not is_available(x.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if x.ndim < 1 or x.numel() == 0:
        raise ValueError("x must have a non-empty last dimension")
    if gamma.ndim != 1 or gamma.numel() != x.shape[-1]:
        raise ValueError("gamma must match the x last dimension")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x dtype must be float16, bfloat16, or float32")
    if gamma.dtype != x.dtype or gamma.device != x.device:
        raise ValueError("gamma must match x dtype and device")
    from .runtime import launch_rms_norm

    return launch_rms_norm(x, gamma, epsilon)


__all__ = ["rms_norm"]

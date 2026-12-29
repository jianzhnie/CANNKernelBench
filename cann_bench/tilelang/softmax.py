"""tilelang implementation for ``softmax``."""

import torch

from ._runtime import is_available


def softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run a standalone TileLang softmax program on an Ascend NPU."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang softmax require an Ascend NPU")
    if not is_available(input.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.shape[normalized_dim] == 0:
        return input.clone()
    from .runtime import launch_softmax

    return launch_softmax(input, normalized_dim)


__all__ = ["softmax"]

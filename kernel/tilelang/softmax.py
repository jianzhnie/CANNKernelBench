"""tilelang implementation for ``softmax``."""

import torch

from ._runtime import is_available


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run a standalone TileLang softmax program on an Ascend NPU."""
    if x.device.type != "npu":
        raise RuntimeError("TileLang softmax require an Ascend NPU")
    if not is_available(x.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x dtype must be float16, bfloat16, or float32")
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    if x.shape[normalized_dim] == 0:
        return x.clone()
    from .runtime import launch_softmax

    return launch_softmax(x, normalized_dim)


__all__ = ["softmax"]

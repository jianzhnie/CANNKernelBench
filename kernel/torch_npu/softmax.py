"""torch_npu bring-up entry point for ``softmax``.

There is no stable dedicated ``torch_npu`` softmax symbol across the supported
CANN releases.  ``torch.softmax`` dispatches to the NPU implementation when its
input is an NPU tensor, so this adapter keeps the backend contract while
avoiding a version-specific private API.
"""

from __future__ import annotations

import torch


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute softmax on an Ascend tensor through PyTorch NPU dispatch."""

    if x.device.type != "npu":
        raise RuntimeError("torch_npu softmax require an Ascend NPU")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("torch_npu softmax supports float16, bfloat16, or float32")
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    return torch.softmax(x, dim=normalized_dim)


__all__ = ["softmax"]

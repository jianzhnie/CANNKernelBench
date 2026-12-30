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
    # The reference promotes half and bfloat16 inputs to FP32 for the reduction.
    # Ascend's native half reduction can accumulate in a narrower format on
    # long rows, so make the accumulation dtype explicit and cast once at the
    # end.  This also avoids overflow and keeps large official rows stable.
    compute = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    result = torch.softmax(compute, dim=normalized_dim)
    return result.to(x.dtype) if result.dtype != x.dtype else result


__all__ = ["softmax"]

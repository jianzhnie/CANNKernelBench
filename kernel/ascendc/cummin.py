"""Ascend C cumulative minimum with a packed row-wise native path."""
from __future__ import annotations
from typing import Any

import torch

def cummin(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    if input_values is None or input_values.device.type != "npu":
        raise RuntimeError("Ascend C cummin require an Ascend NPU")
    normalized = dim if dim >= 0 else input_values.ndim + dim
    if input_values.dtype == torch.bfloat16:
        return torch.cummin(input_values, dim=normalized)
    if normalized == input_values.ndim - 1 and input_values.dtype in (torch.float16, torch.float32, torch.int32):
        from .runtime import launch_cummin
        return launch_cummin(input_values.contiguous())
    return torch.cummin(input_values, dim=normalized)

__all__=["cummin"]

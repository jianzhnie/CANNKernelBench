"""Ascend C cumulative minimum with a packed row-wise native path."""
from __future__ import annotations
from typing import Any

import torch

def cummin(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    if input_values is None or input_values.device.type != "npu":
        raise RuntimeError("Ascend C cummin require an Ascend NPU")
    if not (
        input_values is not None
        and input_values.device.type == "npu"
        and input_values.ndim >= 1
        and (dim if dim >= 0 else input_values.ndim + dim) == input_values.ndim - 1
        and input_values.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32)
    ):
        raise ValueError("Ascend C cummin supports only the last dimension of float16/bfloat16/float32/int32")
    from .runtime import launch_cummin
    return launch_cummin(input_values.contiguous())

__all__=["cummin"]

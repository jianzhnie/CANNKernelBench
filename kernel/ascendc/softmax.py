"""Ascend C softmax with a native row-wise kernel and safe fallback."""
from __future__ import annotations
from typing import Any

import torch

def softmax(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("x", kwargs.get("input"))
    if input_values is None:
        raise TypeError("softmax requires an input tensor")
    dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
    normalized_dim = dim if dim >= 0 else input_values.ndim + dim
    if input_values.device.type != "npu":
        raise RuntimeError("Ascend C softmax requires an Ascend NPU")
    width = input_values.shape[-1]
    if normalized_dim != input_values.ndim - 1 or not 0 < width <= 2048:
        raise ValueError("Ascend C softmax supports only the last dimension with width <= 2048")
    if input_values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Ascend C softmax supports float16, bfloat16, and float32")
    from .runtime import launch_softmax
    return launch_softmax(input_values, normalized_dim)

__all__=["softmax"]

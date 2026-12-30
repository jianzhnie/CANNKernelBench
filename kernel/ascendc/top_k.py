"""Ascend C top-k with a native 1D path and safe fallback."""
from __future__ import annotations
from typing import Any

import torch

def top_k(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("x")
    k = args[1] if len(args) > 1 else kwargs.get("k")
    dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
    largest = args[3] if len(args) > 3 else kwargs.get("largest", True)
    if (
        input_values is not None
        and k is not None
        and input_values.device.type == "npu"
        and input_values.ndim == 1
        and (dim == -1 or dim == 0)
        and input_values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < int(k) <= min(input_values.numel(), 128)
    ):
        from .runtime import launch_topk_1d
        return launch_topk_1d(input_values, int(k), bool(largest))
    if input_values is None or k is None:
        raise TypeError("top_k requires input and k")
    if input_values.device.type != "npu":
        raise RuntimeError("Ascend C top_k requires an Ascend NPU")
    if input_values.ndim != 1 or dim not in (-1, 0):
        raise ValueError("Ascend C top_k supports only a 1D input and dim 0")
    if input_values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Ascend C top_k supports float16, bfloat16, and float32")
    if not 0 < int(k) <= min(input_values.numel(), 128):
        raise ValueError("Ascend C top_k requires 0 < k <= min(numel, 128)")
    from .runtime import launch_topk_1d
    return launch_topk_1d(input_values, int(k), bool(largest))

__all__=["top_k"]

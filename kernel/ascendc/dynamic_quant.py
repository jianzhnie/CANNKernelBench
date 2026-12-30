"""Ascend C dynamic quantization with a row-wise native path."""
from __future__ import annotations
from typing import Any
import torch

def dynamic_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    if x is None:
        raise TypeError("dynamic_quant requires an input tensor")
    if x.device.type != "npu":
        raise RuntimeError("Ascend C dynamic_quant require an Ascend NPU")
    if x.ndim < 1 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Ascend C dynamic_quant supports non-scalar float16/bfloat16/float32 input")
    from .runtime import launch_dynamic_quant
    return launch_dynamic_quant(x)

__all__=["dynamic_quant"]

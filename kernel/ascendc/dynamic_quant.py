"""Ascend C dynamic quantization with a row-wise native path."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference
import torch

def dynamic_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    if x is not None and x.device.type == "npu" and x.ndim >= 1 and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        from .runtime import launch_dynamic_quant
        return launch_dynamic_quant(x)
    from ..torch.reductions import dynamic_quant as reference
    return run_reference(reference, args, kwargs)

__all__=["dynamic_quant"]

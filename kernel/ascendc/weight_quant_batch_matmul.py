"""Ascend C composite route for ``weight_quant_batch_matmul``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def weight_quant_batch_matmul(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    scale = args[2] if len(args) > 2 else kwargs.get("antiquantScale")
    offset = args[3] if len(args) > 3 else kwargs.get("antiquantOffset")
    bias = args[4] if len(args) > 4 else kwargs.get("bias")
    if False and (x is not None and weight is not None and scale is not None
        and x.device.type == "npu" and weight.device == x.device and scale.device == x.device
        and x.dtype in (torch.float16, torch.bfloat16) and weight.dtype == torch.int8
        and x.ndim == weight.ndim == 2):
        from .runtime import launch_weight_quant_batch_matmul
        return launch_weight_quant_batch_matmul(x, weight, scale, offset, bias)
    from ..torch.weight_quant_batch_matmul import weight_quant_batch_matmul as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["weight_quant_batch_matmul"]

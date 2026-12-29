"""Ascend C composite route for ``quant_matmul``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def quant_matmul(*args: Any, **kwargs: Any) -> Any:
    x1 = args[0] if args else kwargs.get("x1")
    x2 = args[1] if len(args) > 1 else kwargs.get("x2")
    scale = args[2] if len(args) > 2 else kwargs.get("scale")
    offset = args[3] if len(args) > 3 else kwargs.get("offset")
    pertoken = args[4] if len(args) > 4 else kwargs.get("pertoken_scale")
    bias = args[5] if len(args) > 5 else kwargs.get("bias")
    output_dtype = args[6] if len(args) > 6 else kwargs.get("output_dtype")
    if (x1 is not None and x2 is not None and scale is not None
        and x1.device.type == "npu" and x2.device == x1.device and scale.device == x1.device
        and x1.dtype == x2.dtype == torch.int8 and x1.ndim == x2.ndim == 2):
        from .runtime import launch_quant_matmul
        return launch_quant_matmul(x1, x2, scale, offset, pertoken, bias, output_dtype)
    from ..torch.quant_matmul import quant_matmul as reference
    return run_reference(reference, args, kwargs)

__all__=["quant_matmul"]

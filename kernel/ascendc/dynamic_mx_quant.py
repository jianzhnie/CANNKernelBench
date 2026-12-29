"""Ascend C composite route for ``dynamic_mx_quant``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def dynamic_mx_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    axis = args[1] if len(args) > 1 else kwargs.get("axis", -1)
    round_mode = args[2] if len(args) > 2 else kwargs.get("round_mode", "rint")
    dst_type = args[3] if len(args) > 3 else kwargs.get("dst_type", 40)
    blocksize = args[4] if len(args) > 4 else kwargs.get("blocksize", 32)
    if (x is not None and x.device.type == "npu" and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (axis == -1 or axis == x.ndim - 1) and x.numel() <= 2_000_000):
        from .runtime import launch_dynamic_mx
        return launch_dynamic_mx(x, axis, round_mode, int(dst_type), int(blocksize))
    from ..torch.dynamic_mx_quant import dynamic_mx_quant as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["dynamic_mx_quant"]

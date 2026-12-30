"""Ascend C composite route for ``grouped_matmul``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def grouped_matmul(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    group_list = args[3] if len(args) > 3 else kwargs.get("group_list")
    split_item = args[4] if len(args) > 4 else kwargs.get("split_item", 0)
    transpose_weight = args[5] if len(args) > 5 else kwargs.get("transpose_weight", False)
    if (x is not None and weight is not None and group_list is not None
        and x.device.type == "npu" and weight.device == x.device
        and x.dtype in (torch.float16, torch.float32)
        and weight.dtype == x.dtype and x.ndim == 2 and weight.ndim == 3):
        from .runtime import launch_grouped_matmul
        return launch_grouped_matmul(x, weight, bias, group_list, int(split_item), bool(transpose_weight))
    from ..torch.grouped_matmul import grouped_matmul as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["grouped_matmul"]

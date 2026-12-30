"""Ascend C composite route for ``grouped_matmul_swiglu_quant``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def grouped_matmul_swiglu_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    weight_scale = args[2] if len(args) > 2 else kwargs.get("weight_scale")
    x_scale = args[3] if len(args) > 3 else kwargs.get("x_scale")
    group_list = args[4] if len(args) > 4 else kwargs.get("group_list")
    large_workload = (
        x is not None and weight is not None and x.ndim == 2 and weight.ndim == 3
        and int(x.shape[0]) * int(x.shape[1]) * int(weight.shape[2]) > 100_000_000
    )
    if large_workload and x.device.type == "npu":
        from ..torch.grouped_matmul_swiglu_quant import grouped_matmul_swiglu_quant as reference

        return run_reference(reference, args, kwargs)
    if (x is not None and weight is not None and weight_scale is not None and x_scale is not None
        and x.device.type == "npu" and all(t.device == x.device for t in (weight, weight_scale, x_scale))
        and x.dtype == weight.dtype == torch.int8 and weight_scale.dtype == x_scale.dtype == torch.float32
        and x.ndim == 2 and weight.ndim == 3):
        from .runtime import launch_grouped_matmul_swiglu_quant
        return launch_grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list)
    from ..torch.grouped_matmul_swiglu_quant import grouped_matmul_swiglu_quant as reference
    return run_reference(reference, args, kwargs)

__all__=["grouped_matmul_swiglu_quant"]

"""Ascend C composite route for ``linear_cross_entropy``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def linear_cross_entropy(*args: Any, **kwargs: Any) -> Any:
    hidden = args[0] if args else kwargs.get("hidden")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    labels = args[2] if len(args) > 2 else kwargs.get("labels")
    reduction = args[3] if len(args) > 3 else kwargs.get("reduction", "mean")
    ignore_index = args[4] if len(args) > 4 else kwargs.get("ignore_index", -100)
    large_workload = (
        hidden is not None and weight is not None
        and hidden.ndim == weight.ndim == 2
        and int(hidden.shape[0]) * int(hidden.shape[1]) * int(weight.shape[0])
        > 100_000_000
    )
    if large_workload and hidden.device.type == "npu":
        from ..torch.linear_cross_entropy import linear_cross_entropy as reference

        return run_reference(reference, args, kwargs)
    if (hidden is not None and weight is not None and labels is not None
        and hidden.device.type == "npu" and weight.device == hidden.device and labels.device == hidden.device
        and hidden.dtype in (torch.float16, torch.bfloat16, torch.float32) and weight.dtype == hidden.dtype
        and labels.dtype in (torch.int32, torch.int64) and hidden.ndim == weight.ndim == 2 and labels.ndim == 1):
        from .runtime import launch_linear_cross_entropy
        return launch_linear_cross_entropy(hidden, weight, labels, reduction, int(ignore_index))
    from ..torch.linear_cross_entropy import linear_cross_entropy as reference
    return run_reference(reference, args, kwargs)

__all__=["linear_cross_entropy"]

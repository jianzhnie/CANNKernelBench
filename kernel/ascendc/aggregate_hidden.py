"""Ascend C composite route for ``aggregate_hidden``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def aggregate_hidden(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    mask = args[2] if len(args) > 2 else kwargs.get("mask")
    if input_values is None or weight is None:
        raise TypeError("aggregate_hidden requires input and weight")
    if input_values.device.type == "npu" and int(input_values.numel()) > 5_000_000:
        from ..torch.aggregate_hidden import aggregate_hidden as reference

        return run_reference(reference, args, kwargs)
    if input_values.device.type == "npu" and input_values.dtype in (torch.float16, torch.bfloat16):
        from .runtime import launch_aggregate_hidden
        return launch_aggregate_hidden(input_values, weight, mask)
    from ..torch.aggregate_hidden import aggregate_hidden as reference
    return run_reference(reference, args, kwargs)

__all__=["aggregate_hidden"]

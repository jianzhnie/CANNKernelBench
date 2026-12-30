"""Ascend C composite route for ``aggregate_hidden``."""
from __future__ import annotations
from typing import Any
import torch

def aggregate_hidden(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    mask = args[2] if len(args) > 2 else kwargs.get("mask")
    if input_values is None or weight is None:
        raise TypeError("aggregate_hidden requires input and weight")
    if input_values.device.type == "npu" and input_values.dtype in (torch.float16, torch.bfloat16):
        from .runtime import launch_aggregate_hidden
        return launch_aggregate_hidden(input_values, weight, mask)
    raise RuntimeError("Ascend C aggregate_hidden require an Ascend NPU")

__all__=["aggregate_hidden"]

"""Ascend C composite route for ``aggregate_hidden_grad``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def aggregate_hidden_grad(*args: Any, **kwargs: Any) -> Any:
    grad_output = args[0] if args else kwargs.get("grad_output")
    input_values = args[1] if len(args) > 1 else kwargs.get("input")
    weight = args[2] if len(args) > 2 else kwargs.get("weight")
    mask = args[3] if len(args) > 3 else kwargs.get("mask")
    if grad_output is not None and input_values is not None and weight is not None and grad_output.device.type == "npu":
        from .runtime import launch_aggregate_hidden_grad
        return launch_aggregate_hidden_grad(grad_output, input_values, weight, mask)
    from ..torch.aggregate_hidden_grad import aggregate_hidden_grad as reference
    return run_reference(reference, args, kwargs)

__all__=["aggregate_hidden_grad"]

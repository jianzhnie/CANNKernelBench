"""Ascend C composite route for ``conv_3d_backprop_filter``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def conv_3d_backprop_filter(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    grad = args[1] if len(args) > 1 else kwargs.get("grad")
    strides = args[2] if len(args) > 2 else kwargs.get("strides")
    pads = args[3] if len(args) > 3 else kwargs.get("pads")
    dilations = args[4] if len(args) > 4 else kwargs.get("dilations")
    groups = args[5] if len(args) > 5 else kwargs.get("groups", 1)
    filter_size = args[6] if len(args) > 6 else kwargs.get("filter_size")
    large_workload = (
        x is not None and grad is not None and x.ndim == grad.ndim == 5
        and int(x.numel()) + int(grad.numel()) > 5_000_000
    )
    if large_workload and x.device.type == "npu":
        from ..torch.conv_3d_backprop_filter import conv_3d_backprop_filter as reference

        return run_reference(reference, args, kwargs)
    if (x is not None and grad is not None and x.device.type == "npu" and grad.device == x.device
        and x.dtype in (torch.float16, torch.bfloat16) and grad.dtype == x.dtype
        and x.ndim == grad.ndim == 5 and filter_size is not None):
        from .runtime import launch_conv3d_backprop_filter
        return launch_conv3d_backprop_filter(x, grad, strides, pads, dilations, int(groups), filter_size)
    from ..torch.conv_3d_backprop_filter import conv_3d_backprop_filter as reference
    return run_reference(reference, args, kwargs)

__all__=["conv_3d_backprop_filter"]

"""Standalone Ascend C 3D convolution filter gradient."""
from __future__ import annotations
from typing import Any

def conv_3d_backprop_filter(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    grad = args[1] if len(args) > 1 else kwargs.get("grad")
    strides = args[2] if len(args) > 2 else kwargs.get("strides")
    pads = args[3] if len(args) > 3 else kwargs.get("pads")
    dilations = args[4] if len(args) > 4 else kwargs.get("dilations")
    groups = args[5] if len(args) > 5 else kwargs.get("groups", 1)
    filter_size = args[6] if len(args) > 6 else kwargs.get("filter_size")
    if x is None or grad is None or x.device.type != "npu" or grad.device != x.device:
        raise RuntimeError("Ascend C conv_3d_backprop_filter requires NPU tensors")
    from .runtime import launch_conv3d_backprop_filter
    return launch_conv3d_backprop_filter(x, grad, strides, pads, dilations, int(groups), filter_size)

__all__ = ["conv_3d_backprop_filter"]

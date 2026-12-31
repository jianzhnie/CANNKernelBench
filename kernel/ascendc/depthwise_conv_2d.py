"""Standalone Ascend C depthwise 2D convolution."""
from __future__ import annotations
from typing import Any

def depthwise_conv_2d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    filt = args[1] if len(args) > 1 else kwargs.get("weight")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    stride = args[4] if len(args) > 4 else kwargs.get("stride")
    padding = args[5] if len(args) > 5 else kwargs.get("padding")
    dilation = args[6] if len(args) > 6 else kwargs.get("dilation", [1, 1])
    if any(t is None for t in (x, filt, bias)) or x.device.type != "npu":
        raise RuntimeError("Ascend C depthwise_conv_2d requires NPU tensors")
    if any(t.device != x.device for t in (filt, bias)):
        raise RuntimeError("Ascend C depthwise_conv_2d requires one NPU device")
    from .runtime import launch_depthwise_conv2d
    return launch_depthwise_conv2d(x, filt, bias, stride, padding, dilation)

__all__ = ["depthwise_conv_2d"]

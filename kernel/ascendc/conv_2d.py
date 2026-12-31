"""Standalone Ascend C 2D convolution."""
from __future__ import annotations
from typing import Any

def conv_2d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    filt = args[1] if len(args) > 1 else kwargs.get("filter")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    strides = args[3] if len(args) > 3 else kwargs.get("strides")
    pads = args[4] if len(args) > 4 else kwargs.get("pads")
    dilations = args[5] if len(args) > 5 else kwargs.get("dilations", [1, 1])
    if any(t is None for t in (x, filt, bias)) or x.device.type != "npu":
        raise RuntimeError("Ascend C conv_2d requires NPU tensors")
    if any(t.device != x.device for t in (filt, bias)):
        raise RuntimeError("Ascend C conv_2d requires one NPU device")
    from .runtime import launch_conv2d
    return launch_conv2d(x, filt, bias, strides, pads, dilations)

__all__ = ["conv_2d"]

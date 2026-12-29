"""Ascend C composite route for ``dilation_2d``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def dilation_2d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    filt = args[1] if len(args) > 1 else kwargs.get("filter")
    strides = args[2] if len(args) > 2 else kwargs.get("strides")
    rates = args[3] if len(args) > 3 else kwargs.get("rates")
    padding = args[4] if len(args) > 4 else kwargs.get("padding_mode", "SAME")
    pads = args[5] if len(args) > 5 else kwargs.get("pads", [0, 0, 0, 0])
    data_format = args[7] if len(args) > 7 else kwargs.get("data_format", "NHWC")
    if (x is not None and filt is not None and x.device.type == "npu" and x.dtype == torch.float16
            and padding == "VALID" and not any(pads) and data_format == "NHWC"):
        from .runtime import launch_dilation_2d
        return launch_dilation_2d(x, filt, strides, rates)
    from ..torch.dilation_2d import dilation_2d as reference
    return run_reference(reference, args, kwargs)

__all__=["dilation_2d"]

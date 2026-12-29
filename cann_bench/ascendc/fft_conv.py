"""Ascend C composite route for ``fft_conv``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def fft_conv(*args: Any, **kwargs: Any) -> Any:
    u = args[0] if args else kwargs.get("u")
    k_filter = args[1] if len(args) > 1 else kwargs.get("k_filter")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    if (u is not None and k_filter is not None and bias is not None and u.device.type == "npu"
        and all(t.device == u.device for t in (k_filter, bias)) and u.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and k_filter.dtype == u.dtype and bias.dtype == u.dtype and u.ndim == 3 and k_filter.ndim == 2 and bias.ndim == 1):
        from .runtime import launch_fft_conv
        return launch_fft_conv(u, k_filter, bias)
    from ..torch.fft_conv import fft_conv as reference
    return run_reference(reference, args, kwargs)

__all__=["fft_conv"]

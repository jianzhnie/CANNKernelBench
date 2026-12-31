"""Standalone Ascend C FFT convolution kernel."""
from __future__ import annotations
from typing import Any

def fft_conv(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("u")
    filt = args[1] if len(args) > 1 else kwargs.get("k_filter")
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    if any(t is None for t in (x, filt, bias)) or x.device.type != "npu":
        raise RuntimeError("Ascend C fft_conv requires NPU tensors")
    if any(t.device != x.device for t in (filt, bias)):
        raise RuntimeError("Ascend C fft_conv requires one NPU device")
    from .runtime import launch_fft_conv
    return launch_fft_conv(x, filt, bias)

__all__ = ["fft_conv"]

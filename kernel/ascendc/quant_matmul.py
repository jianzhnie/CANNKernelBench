"""Standalone Ascend C quantized matrix multiplication."""
from __future__ import annotations
from typing import Any

def quant_matmul(*args: Any, **kwargs: Any) -> Any:
    x1 = args[0] if args else kwargs.get("x1")
    x2 = args[1] if len(args) > 1 else kwargs.get("x2")
    scale = args[2] if len(args) > 2 else kwargs.get("scale")
    offset = kwargs.get("offset")
    pertoken_scale = kwargs.get("pertoken_scale")
    bias = kwargs.get("bias")
    output_dtype = kwargs.get("output_dtype")
    if any(t is None for t in (x1, x2, scale)) or x1.device.type != "npu":
        raise RuntimeError("Ascend C quant_matmul requires NPU tensors")
    if any(t.device != x1.device for t in (x2, scale, offset, pertoken_scale, bias) if t is not None):
        raise RuntimeError("Ascend C quant_matmul requires one NPU device")
    from .runtime import launch_quant_matmul
    return launch_quant_matmul(x1, x2, scale, offset, pertoken_scale, bias, output_dtype)

__all__ = ["quant_matmul"]

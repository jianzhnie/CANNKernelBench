"""Standalone Ascend C weight-quantized batch matrix multiplication."""
from __future__ import annotations
from typing import Any

def weight_quant_batch_matmul(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    scale = args[2] if len(args) > 2 else kwargs.get("antiquantScale")
    offset = args[3] if len(args) > 3 else kwargs.get("antiquantOffset")
    bias = args[4] if len(args) > 4 else kwargs.get("bias")
    if any(t is None for t in (x, weight, scale)) or x.device.type != "npu":
        raise RuntimeError("Ascend C weight_quant_batch_matmul requires NPU tensors")
    if any(t.device != x.device for t in (weight, scale, offset, bias) if t is not None):
        raise RuntimeError("Ascend C weight_quant_batch_matmul requires one NPU device")
    from .runtime import launch_weight_quant_batch_matmul
    return launch_weight_quant_batch_matmul(x, weight, scale, offset, bias)

__all__ = ["weight_quant_batch_matmul"]

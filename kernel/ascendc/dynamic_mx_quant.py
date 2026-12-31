"""Standalone Ascend C dynamic MX quantization."""
from __future__ import annotations
from typing import Any

def dynamic_mx_quant(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    axis = args[1] if len(args) > 1 else kwargs.get("axis", -1)
    round_mode = args[2] if len(args) > 2 else kwargs.get("round_mode", "rint")
    dst_type = args[3] if len(args) > 3 else kwargs.get("dst_type", 40)
    blocksize = args[4] if len(args) > 4 else kwargs.get("blocksize", 32)
    if x is None or x.device.type != "npu":
        raise RuntimeError("Ascend C dynamic_mx_quant requires an NPU tensor")
    from .runtime import launch_dynamic_mx
    return launch_dynamic_mx(x, axis, round_mode, int(dst_type), int(blocksize))

__all__ = ["dynamic_mx_quant"]

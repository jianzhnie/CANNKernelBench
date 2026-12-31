"""Standalone Ascend C AddRmsNormDynamicQuant."""
from __future__ import annotations
from typing import Any

def add_rms_norm_dynamic_quant(*args: Any, **kwargs: Any) -> Any:
    x1 = args[0] if args else kwargs.get("x1")
    x2 = args[1] if len(args) > 1 else kwargs.get("x2")
    gamma = args[2] if len(args) > 2 else kwargs.get("gamma")
    epsilon = args[3] if len(args) > 3 else kwargs.get("epsilon", 1e-6)
    if any(t is None for t in (x1, x2, gamma)) or x1.device.type != "npu":
        raise RuntimeError("Ascend C add_rms_norm_dynamic_quant requires NPU tensors")
    if any(t.device != x1.device for t in (x2, gamma)):
        raise RuntimeError("Ascend C add_rms_norm_dynamic_quant requires one NPU device")
    from .runtime import launch_add_rms_norm_dynamic_quant
    return launch_add_rms_norm_dynamic_quant(x1, x2, gamma, float(epsilon))

__all__ = ["add_rms_norm_dynamic_quant"]

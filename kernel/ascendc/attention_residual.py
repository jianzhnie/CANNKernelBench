"""Standalone Ascend C attention residual kernel."""
from __future__ import annotations
from typing import Any

def attention_residual(*args: Any, **kwargs: Any) -> Any:
    v = args[0] if args else kwargs.get("v_stack")
    x = args[1] if len(args) > 1 else kwargs.get("x")
    w = args[2] if len(args) > 2 else kwargs.get("w")
    gamma = args[3] if len(args) > 3 else kwargs.get("gamma")
    alpha = args[4] if len(args) > 4 else kwargs.get("alpha")
    epsilon = args[5] if len(args) > 5 else kwargs.get("epsilon", 1e-6)
    if any(t is None for t in (v, x, w, gamma)) or v.device.type != "npu":
        raise RuntimeError("Ascend C attention_residual requires NPU tensors")
    if any(t.device != v.device for t in (x, w, gamma)):
        raise RuntimeError("Ascend C attention_residual requires one NPU device")
    from .runtime import launch_attention_residual
    return launch_attention_residual(v, x, w, gamma, float(alpha), float(epsilon))

__all__ = ["attention_residual"]

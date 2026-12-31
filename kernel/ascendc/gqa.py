"""Standalone Ascend C grouped-query attention."""
from __future__ import annotations
from typing import Any

def gqa(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    scale = args[3] if len(args) > 3 else kwargs.get("scaleValue", -1.0)
    causal = args[4] if len(args) > 4 else kwargs.get("is_causal", False)
    if any(t is None for t in (query, key, value)) or query.device.type != "npu":
        raise RuntimeError("Ascend C gqa requires NPU tensors")
    if any(t.device != query.device for t in (key, value)):
        raise RuntimeError("Ascend C gqa requires one NPU device")
    from .runtime import launch_gqa
    actual_scale = float(scale) if float(scale) > 0 else query.shape[-1] ** -0.5
    return launch_gqa(query, key, value, actual_scale, bool(causal))

__all__ = ["gqa"]

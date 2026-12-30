"""Ascend C composite route for ``gqa``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def gqa(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    scale_value = args[3] if len(args) > 3 else kwargs.get("scaleValue", -1.0)
    causal = args[4] if len(args) > 4 else kwargs.get("is_causal", False)
    if (query is not None and key is not None and value is not None and query.device.type == "npu"
        and all(t.device == query.device for t in (key, value)) and query.dtype == torch.float16
        and key.dtype == value.dtype == query.dtype and query.ndim == key.ndim == value.ndim == 4
        and query.shape[-1] == key.shape[-1] and query.shape[2] % key.shape[2] == 0
        and key.shape[1] <= 1024):
        from .runtime import launch_gqa
        scale = float(scale_value) if float(scale_value) > 0 else query.shape[-1] ** -0.5
        return launch_gqa(query, key, value, scale, bool(causal))
    from ..torch.gqa import gqa as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["gqa"]

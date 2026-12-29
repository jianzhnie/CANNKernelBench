"""Ascend C KV-cache append with a native paged update path."""
from __future__ import annotations
from typing import Any

import torch

from ._composite import run_reference

def kv_cache_append(*args: Any, **kwargs: Any) -> Any:
    k_cache = args[0] if args else kwargs.get("k_cache")
    v_cache = args[1] if len(args) > 1 else kwargs.get("v_cache")
    new_k = args[2] if len(args) > 2 else kwargs.get("new_k")
    new_v = args[3] if len(args) > 3 else kwargs.get("new_v")
    slot_mapping = args[4] if len(args) > 4 else kwargs.get("slot_mapping")
    if (
        k_cache is not None
        and v_cache is not None
        and new_k is not None
        and new_v is not None
        and slot_mapping is not None
        and k_cache.device.type == "npu"
        and all(t.device == k_cache.device for t in (v_cache, new_k, new_v, slot_mapping))
        and k_cache.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and v_cache.dtype == new_k.dtype == new_v.dtype == k_cache.dtype
    ):
        from .runtime import launch_kv_cache_append
        return launch_kv_cache_append(k_cache, v_cache, new_k, new_v, slot_mapping)
    from ..torch.kv_cache_append import kv_cache_append as reference
    return run_reference(reference, args, kwargs)

__all__=["kv_cache_append"]

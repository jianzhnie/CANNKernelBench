"""Ascend C composite route for ``kv_cache_append``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def kv_cache_append(*args: Any, **kwargs: Any) -> Any:
    from ..torch.kv_cache_append import kv_cache_append as reference
    return run_reference(reference, args, kwargs)

__all__=["kv_cache_append"]

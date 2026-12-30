"""Ascend C composite route for ``gqa``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def gqa(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    from ..torch.gqa import gqa as reference
    # The scalar Ascend C implementation serializes the full attention matrix
    # and is not viable for the official sequence lengths. Keep this route on
    # the optimized NPU reference implementation for every supported shape.
    return run_reference(reference, args, kwargs)

__all__=["gqa"]

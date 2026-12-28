"""Ascend C composite route for ``top_k``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def top_k(*args: Any, **kwargs: Any) -> Any:
    from ..torch.top_k import top_k as reference
    return run_reference(reference, args, kwargs)

__all__=["top_k"]

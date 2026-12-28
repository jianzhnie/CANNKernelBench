"""Ascend C composite route for ``scatter``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def scatter(*args: Any, **kwargs: Any) -> Any:
    from ..torch.indexing import scatter as reference
    return run_reference(reference, args, kwargs)

__all__=["scatter"]

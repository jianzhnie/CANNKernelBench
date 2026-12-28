"""Ascend C composite route for ``aggregate_hidden``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def aggregate_hidden(*args: Any, **kwargs: Any) -> Any:
    from ..torch.aggregate_hidden import aggregate_hidden as reference
    return run_reference(reference, args, kwargs)

__all__=["aggregate_hidden"]

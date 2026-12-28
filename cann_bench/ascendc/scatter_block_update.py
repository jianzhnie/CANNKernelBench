"""Ascend C composite route for ``scatter_block_update``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def scatter_block_update(*args: Any, **kwargs: Any) -> Any:
    from ..torch.scatter_block_update import scatter_block_update as reference
    return run_reference(reference, args, kwargs)

__all__=["scatter_block_update"]

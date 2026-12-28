"""Ascend C composite route for ``unique``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def unique(*args: Any, **kwargs: Any) -> Any:
    from ..torch.unique import unique as reference
    return run_reference(reference, args, kwargs)

__all__=["unique"]

"""Ascend C composite route for ``transpose``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def transpose(*args: Any, **kwargs: Any) -> Any:
    from ..torch.transpose import transpose as reference
    return run_reference(reference, args, kwargs)

__all__=["transpose"]

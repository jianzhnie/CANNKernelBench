"""Ascend C composite route for ``strided_slice``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def strided_slice(*args: Any, **kwargs: Any) -> Any:
    from ..torch.strided_slice import strided_slice as reference
    return run_reference(reference, args, kwargs)

__all__=["strided_slice"]

"""Ascend C composite route for ``linear_cross_entropy``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def linear_cross_entropy(*args: Any, **kwargs: Any) -> Any:
    from ..torch.linear_cross_entropy import linear_cross_entropy as reference
    return run_reference(reference, args, kwargs)

__all__=["linear_cross_entropy"]

"""Ascend C composite route for ``cummin``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def cummin(*args: Any, **kwargs: Any) -> Any:
    from ..torch.reductions import cummin as reference
    return run_reference(reference, args, kwargs)

__all__=["cummin"]

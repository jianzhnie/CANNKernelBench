"""Ascend C composite route for ``rms_norm``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def rms_norm(*args: Any, **kwargs: Any) -> Any:
    from ..torch.reductions import rms_norm as reference
    return run_reference(reference, args, kwargs)

__all__=["rms_norm"]

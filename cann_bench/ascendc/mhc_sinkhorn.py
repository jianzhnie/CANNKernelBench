"""Ascend C composite route for ``mhc_sinkhorn``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def mhc_sinkhorn(*args: Any, **kwargs: Any) -> Any:
    from ..torch.mhc_sinkhorn import mhc_sinkhorn as reference
    return run_reference(reference, args, kwargs)

__all__=["mhc_sinkhorn"]

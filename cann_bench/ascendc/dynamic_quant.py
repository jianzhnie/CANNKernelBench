"""Ascend C composite route for ``dynamic_quant``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def dynamic_quant(*args: Any, **kwargs: Any) -> Any:
    from ..torch.reductions import dynamic_quant as reference
    return run_reference(reference, args, kwargs)

__all__=["dynamic_quant"]

"""Ascend C composite route for ``softmax``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def softmax(*args: Any, **kwargs: Any) -> Any:
    from ..torch.reductions import softmax as reference
    return run_reference(reference, args, kwargs)

__all__=["softmax"]

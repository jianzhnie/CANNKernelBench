"""Ascend C composite route for ``unsorted_segment_sum``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def unsorted_segment_sum(*args: Any, **kwargs: Any) -> Any:
    from ..torch.indexing import unsorted_segment_sum as reference
    return run_reference(reference, args, kwargs)

__all__=["unsorted_segment_sum"]

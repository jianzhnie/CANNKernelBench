"""Ascend C composite route for ``apply_rotary_pos_emb``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def apply_rotary_pos_emb(*args: Any, **kwargs: Any) -> Any:
    from ..torch.fused import apply_rotary_pos_emb as reference
    return run_reference(reference, args, kwargs)

__all__=["apply_rotary_pos_emb"]

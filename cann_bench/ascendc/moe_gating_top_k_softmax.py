"""Ascend C composite route for ``moe_gating_top_k_softmax``."""
from __future__ import annotations
from typing import Any
from ._composite import run_reference

def moe_gating_top_k_softmax(*args: Any, **kwargs: Any) -> Any:
    from ..torch.moe_gating_top_k_softmax import moe_gating_top_k_softmax as reference
    return run_reference(reference, args, kwargs)

__all__=["moe_gating_top_k_softmax"]

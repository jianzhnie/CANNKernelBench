"""Ascend C composite route for ``moe_gating_top_k_softmax``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def moe_gating_top_k_softmax(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    finished = args[1] if len(args) > 1 else kwargs.get("finished")
    k = args[2] if len(args) > 2 else kwargs.get("k", 1)
    if (x is not None and x.device.type == "npu" and x.dtype in (torch.float16, torch.float32)
        and x.ndim >= 2 and 0 < int(k) <= x.shape[-1]):
        from .runtime import launch_moe_gating_top_k_softmax
        return launch_moe_gating_top_k_softmax(x, finished, int(k))
    from ..torch.moe_gating_top_k_softmax import moe_gating_top_k_softmax as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["moe_gating_top_k_softmax"]

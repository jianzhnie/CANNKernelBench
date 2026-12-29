"""Ascend C composite route for ``kimi_delta_attention``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def kimi_delta_attention(*args: Any, **kwargs: Any) -> Any:
    q = args[0] if args else kwargs.get("q")
    k = args[1] if len(args) > 1 else kwargs.get("k")
    v = args[2] if len(args) > 2 else kwargs.get("v")
    g = args[3] if len(args) > 3 else kwargs.get("g")
    beta = args[4] if len(args) > 4 else kwargs.get("beta")
    state = args[5] if len(args) > 5 else kwargs.get("initial_state")
    norm = args[6] if len(args) > 6 else kwargs.get("use_qk_l2norm", True)
    scale = args[7] if len(args) > 7 else kwargs.get("scaleValue", -1.0)
    if (q is not None and k is not None and v is not None and g is not None and beta is not None and state is not None
        and q.device.type == "npu" and all(t.device == q.device for t in (k, v, g, beta, state))
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.shape[0] * q.shape[1] * q.shape[2] * q.shape[3] * v.shape[3] <= 2_000_000):
        from .runtime import launch_kimi_delta
        actual_scale = float(scale) if float(scale) > 0 else q.shape[-1] ** -0.5
        return launch_kimi_delta(q, k, v, g, beta, state, bool(norm), actual_scale)
    from ..torch.kimi_delta_attention import kimi_delta_attention as reference
    return run_reference(reference, args, kwargs)

__all__=["kimi_delta_attention"]

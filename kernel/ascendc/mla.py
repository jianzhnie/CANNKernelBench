"""Ascend C composite route for ``mla``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def mla(*args: Any, **kwargs: Any) -> Any:
    q_nope = args[0] if args else kwargs.get("q_nope")
    q_rope = args[1] if len(args) > 1 else kwargs.get("q_rope")
    k_nope = args[2] if len(args) > 2 else kwargs.get("k_nope")
    k_rope = args[3] if len(args) > 3 else kwargs.get("k_rope")
    value = args[4] if len(args) > 4 else kwargs.get("v")
    heads = args[5] if len(args) > 5 else kwargs.get("numKVHeads", 1)
    scale = args[6] if len(args) > 6 else kwargs.get("scaleValue", -1.0)
    layout = args[7] if len(args) > 7 else kwargs.get("inputLayout", "BSND")
    causal = args[8] if len(args) > 8 else kwargs.get("is_causal", False)
    if (q_nope is not None and q_nope.device.type == "npu" and q_nope.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q_nope.numel() <= 1_000_000 and k_nope is not None and k_nope.shape[1] <= 1024):
        from .runtime import launch_mla
        dquery = q_nope.shape[-1] + q_rope.shape[-1]
        actual_scale = float(scale) if float(scale) > 0 else dquery ** -0.5
        return launch_mla(q_nope, q_rope, k_nope, k_rope, value, actual_scale, bool(causal), layout)
    from ..torch.mla import mla as reference
    return run_reference(reference, args, kwargs)

__all__=["mla"]

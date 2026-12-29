"""Ascend C composite route for ``moe_re_routing``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def moe_re_routing(*args: Any, **kwargs: Any) -> Any:
    tokens = args[0] if args else kwargs.get("tokens")
    counts = args[1] if len(args) > 1 else kwargs.get("expert_token_num_per_rank")
    scales = args[2] if len(args) > 2 else kwargs.get("per_token_scales")
    if tokens is not None and counts is not None and tokens.device.type == "npu" and tokens.dtype == torch.float32:
        from .runtime import launch_moe_reroute_f32
        return launch_moe_reroute_f32(tokens, counts, scales)
    from ..torch.moe_re_routing import moe_re_routing as reference
    return run_reference(reference, args, kwargs)

__all__=["moe_re_routing"]

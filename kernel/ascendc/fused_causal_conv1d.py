"""Ascend C composite route for ``fused_causal_conv1d``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def fused_causal_conv1d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    weight = args[1] if len(args) > 1 else kwargs.get("weight")
    states = args[2] if len(args) > 2 else kwargs.get("conv_states")
    if x is not None and weight is not None and states is not None:
        query_start = args[3] if len(args) > 3 else kwargs.get("query_start_loc")
        cache_indices = args[4] if len(args) > 4 else kwargs.get("cache_indices")
        num_computed = args[6] if len(args) > 6 else kwargs.get("num_computed_tokens")
        # Positional ordering follows tasks/level4/fused_causal_conv1d/proto.yaml.
        # The activation and run_mode fields come after the integer controls.
        activation = args[16] if len(args) > 16 else kwargs.get("activation")
        residual = args[12] if len(args) > 12 else kwargs.get("residual_connection", 1)
        conv_mode = args[14] if len(args) > 14 else kwargs.get("conv_mode", 1)
        if (x.device.type == "npu" and x.ndim == 2 and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and weight.ndim == 2 and states.ndim == 3 and query_start is None
            and (cache_indices is None or (cache_indices.ndim == 1 and cache_indices.numel() == 1))
            and (num_computed is None or int(num_computed.reshape(-1)[0].item()) == 0)
            and states.shape[0] == 1 and x.numel() <= 2_000_000):
            from .runtime import launch_fused_causal_conv
            slot = 0 if cache_indices is None else int(cache_indices.reshape(-1)[0].item())
            computed = 0 if num_computed is None else int(num_computed.reshape(-1)[0].item())
            return launch_fused_causal_conv(x, weight, states, slot, computed, bool(residual), activation, int(conv_mode))
    from ..torch.fused_causal_conv1d import fused_causal_conv1d as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["fused_causal_conv1d"]

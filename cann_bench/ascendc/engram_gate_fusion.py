"""Ascend C composite route for ``engram_gate_fusion``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def engram_gate_fusion(*args: Any, **kwargs: Any) -> Any:
    keys = args[0] if args else kwargs.get("keys")
    hidden = args[1] if len(args) > 1 else kwargs.get("hidden_states")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    if keys is not None and keys.device.type == "npu" and keys.dtype in (torch.float16, torch.bfloat16, torch.float32) and keys.numel() <= 2_000_000:
        attrs = {"hc_mult": args[8] if len(args) > 8 else kwargs.get("hc_mult", 4), "hidden_size": args[9] if len(args) > 9 else kwargs.get("hidden_size", keys.shape[-1]), "kernel_size": args[10] if len(args) > 10 else kwargs.get("kernel_size", 4), "dilation": args[11] if len(args) > 11 else kwargs.get("dilation", 3), "norm_eps": args[12] if len(args) > 12 else kwargs.get("norm_eps", 1e-5)}
        from .runtime import launch_engram
        state = args[7] if len(args) > 7 else kwargs.get("conv_state")
        return launch_engram(keys, hidden, value, args[3], args[4], args[5], args[6], state, attrs)
    from ..torch.engram_gate_fusion import engram_gate_fusion as reference
    return run_reference(reference, args, kwargs)

__all__=["engram_gate_fusion"]

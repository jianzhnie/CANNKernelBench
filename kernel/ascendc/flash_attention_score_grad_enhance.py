"""Ascend C composite route for ``flash_attention_score_grad_enhance``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def flash_attention_score_grad_enhance(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    dy = args[3] if len(args) > 3 else kwargs.get("dy")
    layout = args[5] if len(args) > 5 else kwargs.get("input_layout", "TND")
    pse = args[6] if len(args) > 6 else kwargs.get("pse")
    atten_mask = args[8] if len(args) > 8 else kwargs.get("atten_mask")
    scale = kwargs.get("scale", kwargs.get("scale_value", args[16] if len(args) > 16 else 1.0))
    keep_prob = kwargs.get("keep_prob", args[18] if len(args) > 18 else 1.0)
    causal = bool(kwargs.get("sparse_mode", args[27] if len(args) > 27 else 0) in (2, 3, 4))
    if (query is not None and key is not None and value is not None and dy is not None
        and query.device.type == "npu" and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and layout in ("TND", "BSND") and pse is None and atten_mask is None and keep_prob == 1.0
        and query.numel() <= 200_000 and query.shape[-2] == key.shape[-2]):
        from .runtime import launch_flash_grad
        return launch_flash_grad(query, key, value, dy, float(scale), causal, layout)
    from ..torch.flash_attention_score_grad_enhance import flash_attention_score_grad_enhance as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["flash_attention_score_grad_enhance"]

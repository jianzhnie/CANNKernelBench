"""Ascend C RoPE with a native table-based path and safe fallback."""
from __future__ import annotations
from typing import Any

import torch

from ._composite import run_reference

def apply_rotary_pos_emb(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    cosine = args[2] if len(args) > 2 else kwargs.get("cos")
    sine = args[3] if len(args) > 3 else kwargs.get("sin")
    layout = args[4] if len(args) > 4 else kwargs.get("layout", 0)
    rotary_mode = args[5] if len(args) > 5 else kwargs.get("rotaryMode", "half")
    if (
        query is not None
        and key is not None
        and cosine is not None
        and sine is not None
        and query.device.type == "npu"
        and all(t.device == query.device for t in (key, cosine, sine))
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and key.dtype == query.dtype
        and cosine.dtype == query.dtype
        and sine.dtype == query.dtype
        and query.ndim == 4
        and key.shape == query.shape
        and cosine.ndim == 2
        and sine.shape == cosine.shape
        and cosine.shape[1] * 2 == query.shape[-1]
        and layout in (0, 1)
        and rotary_mode in ("half", "interleaved")
    ):
        from .runtime import launch_rope
        return launch_rope(query, key, cosine, sine, int(layout), rotary_mode == "interleaved")
    from ..torch.fused import apply_rotary_pos_emb as reference
    return run_reference(reference, args, kwargs)

__all__=["apply_rotary_pos_emb"]

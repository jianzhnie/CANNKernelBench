"""Ascend C composite route for ``compressed_sparse_attention_core``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def compressed_sparse_attention_core(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    compressed = args[1] if len(args) > 1 else kwargs.get("compressed_kv")
    window = args[2] if len(args) > 2 else kwargs.get("window_kv")
    indices = args[3] if len(args) > 3 else kwargs.get("compressed_indices")
    sink = args[4] if len(args) > 4 else kwargs.get("attn_sink")
    query_start = args[5] if len(args) > 5 else kwargs.get("query_start", 0)
    scale = args[6] if len(args) > 6 else kwargs.get("scaleValue", -1.0)
    if (query is not None and query.device.type == "npu" and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and query.numel() * (indices.shape[-1] + 128) <= 2_000_000):
        from .runtime import launch_compressed_sparse
        actual_scale = float(scale) if float(scale) > 0 else query.shape[-1] ** -0.5
        return launch_compressed_sparse(query, compressed, window, indices, sink, int(query_start), actual_scale)
    from ..torch.compressed_sparse_attention_core import compressed_sparse_attention_core as reference
    return run_reference(reference, args, kwargs)

__all__=["compressed_sparse_attention_core"]

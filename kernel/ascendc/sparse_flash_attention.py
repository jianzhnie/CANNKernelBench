"""Ascend C composite route for ``sparse_flash_attention``."""
from __future__ import annotations
from typing import Any
import torch
def sparse_flash_attention(*args: Any, **kwargs: Any) -> Any:
    query = args[0] if args else kwargs.get("query")
    key = args[1] if len(args) > 1 else kwargs.get("key")
    value = args[2] if len(args) > 2 else kwargs.get("value")
    indices = args[3] if len(args) > 3 else kwargs.get("sparseIndices")
    scale = args[4] if len(args) > 4 else kwargs.get("scaleValue")
    layout = args[5] if len(args) > 5 else kwargs.get("inputLayout", "BSND")
    causal = args[6] if len(args) > 6 else kwargs.get("is_causal", False)
    if (query is not None and query.device.type == "npu" and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and query.numel() * key.shape[1] * indices.shape[-1] <= 2_000_000):
        from .runtime import launch_sparse_attention
        actual_scale = float(scale) if scale is not None and float(scale) > 0 else query.shape[-1] ** -0.5
        return launch_sparse_attention(query, key, value, indices, actual_scale, bool(causal), layout)
    raise RuntimeError("Ascend C sparse_flash_attention does not support this input shape or dtype")

__all__=["sparse_flash_attention"]

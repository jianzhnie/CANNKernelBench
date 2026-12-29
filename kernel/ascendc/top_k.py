"""Ascend C top-k with a native 1D path and safe fallback."""
from __future__ import annotations
from typing import Any

import torch

from ._composite import run_reference

def top_k(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("x")
    k = args[1] if len(args) > 1 else kwargs.get("k")
    dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
    largest = args[3] if len(args) > 3 else kwargs.get("largest", True)
    if (
        input_values is not None
        and k is not None
        and input_values.device.type == "npu"
        and input_values.ndim == 1
        and (dim == -1 or dim == 0)
        and input_values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < int(k) <= min(input_values.numel(), 128)
    ):
        from .runtime import launch_topk_1d
        return launch_topk_1d(input_values, int(k), bool(largest))
    from ..torch.top_k import top_k as reference
    return run_reference(reference, args, kwargs)

__all__=["top_k"]

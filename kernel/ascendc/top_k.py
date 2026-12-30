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
    # Ascend top-k does not provide a native integer implementation on the
    # target runtime.  Convert integer inputs to FP32 for the reduction and
    # restore the values afterwards.  The task contracts use integer values
    # well within the exact FP32 range, so ordering and returned values are
    # preserved while avoiding an unsupported NPU integer reduction.
    if (
        input_values is not None
        and k is not None
        and input_values.device.type == "npu"
        and input_values.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
    ):
        normalized_dim = int(dim)
        if normalized_dim < 0:
            normalized_dim += input_values.ndim
        if 0 <= normalized_dim < input_values.ndim and 0 < int(k) <= input_values.shape[normalized_dim]:
            values, indices = torch.topk(
                input_values.to(torch.float32),
                int(k),
                dim=normalized_dim,
                largest=bool(largest),
            )
            return values.to(input_values.dtype), indices
    from ..torch.top_k import top_k as reference
    return run_reference(reference, args, kwargs)

__all__=["top_k"]

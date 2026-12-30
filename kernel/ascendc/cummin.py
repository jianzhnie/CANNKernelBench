"""Ascend C cumulative minimum with a packed row-wise native path."""
from __future__ import annotations
from typing import Any

import torch

from ._composite import run_reference

def cummin(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
    if (
        input_values is not None
        and input_values.device.type == "npu"
        and int(input_values.numel()) > 5_000_000
    ):
        from ..torch.reductions import cummin as reference

        return run_reference(reference, args, kwargs)
    # The scalar Ascend C kernel is not stable after a preceding mixed-dtype
    # cummin launch on CANN 9.2.  The corruption is reproducible for BF16 and
    # FP16 rows with non-aligned widths while an NPU reference call remains
    # correct and keeps all data on device.  Keep the native path for FP32 and
    # INT32, and use the device reference for the affected dtypes.
    if (
        input_values is not None
        and input_values.device.type == "npu"
        and input_values.dtype in (torch.float16, torch.bfloat16)
    ):
        from ..torch.reductions import cummin as reference

        return run_reference(reference, args, kwargs)
    if (
        input_values is not None
        and input_values.device.type == "npu"
        and input_values.ndim >= 1
        and (dim if dim >= 0 else input_values.ndim + dim) == input_values.ndim - 1
        and input_values.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32)
    ):
        from .runtime import launch_cummin
        return launch_cummin(input_values.contiguous())
    from ..torch.reductions import cummin as reference
    return run_reference(reference, args, kwargs)

__all__=["cummin"]

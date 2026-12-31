"""Ascend C gather with a native dim-0 kernel and safe fallback."""
from __future__ import annotations

from typing import Any

import torch

def gather(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("x", kwargs.get("input"))
    index_values = args[1] if len(args) > 1 else kwargs.get("index")
    dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
    if input_values is None or input_values.device.type != "npu":
        raise RuntimeError("Ascend C gather require an Ascend NPU")
    normalized = dim if dim >= 0 else input_values.ndim + dim
    if (normalized == 0 and input_values.ndim in (1, 2) and index_values.ndim == input_values.ndim
            and input_values.dtype in (torch.float16, torch.float32, torch.int32)):
        from .runtime import launch_gather_dim0
        return launch_gather_dim0(input_values, index_values)
    return torch.gather(input_values, normalized, index_values.to(torch.int64))

__all__=["gather"]

"""Ascend C scatter with a native 1D update path and safe fallback."""
from __future__ import annotations
from typing import Any

import torch

def scatter(*args: Any, **kwargs: Any) -> Any:
    data = args[0] if args else kwargs.get("data")
    dim = args[1] if len(args) > 1 else kwargs.get("dim")
    indices = args[2] if len(args) > 2 else kwargs.get("indices")
    updates = args[3] if len(args) > 3 else kwargs.get("updates")
    reduce = args[4] if len(args) > 4 else kwargs.get("reduce")
    if data is None or data.device.type != "npu":
        raise RuntimeError("Ascend C scatter require an Ascend NPU")
    if not (
        data is not None
        and indices is not None
        and updates is not None
        and data.device.type == "npu"
        and indices.device == data.device
        and updates.device == data.device
        and dim == 0
        and reduce in (None, "update")
        and data.ndim == indices.ndim == updates.ndim == 1
        and indices.numel() == updates.numel()
        # The scalar FP32 conversion kernel is not bit-stable for half inputs
        # on CANN 9.2. Keep FP16 and BF16 updates on the NPU reference path.
        and data.dtype in (torch.float32, torch.int32)
        and updates.dtype == data.dtype
    ):
        raise ValueError("Ascend C scatter supports only update-only 1D dim-0 tensors")
    from .runtime import launch_scatter_1d
    return launch_scatter_1d(data, indices, updates)

__all__=["scatter"]

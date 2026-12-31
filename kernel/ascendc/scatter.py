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
    if indices.device != data.device or updates.device != data.device:
        raise RuntimeError("Ascend C scatter requires one NPU device")
    if (dim == 0 and reduce in (None, "update") and data.ndim == indices.ndim == updates.ndim == 1
            and data.dtype in (torch.float32, torch.int32) and updates.dtype == data.dtype):
        from .runtime import launch_scatter_1d
        return launch_scatter_1d(data, indices, updates)
    if reduce in (None, "update"):
        return data.scatter(dim, indices.to(torch.int64), updates)
    if reduce == "add":
        return data.scatter_add(dim, indices.to(torch.int64), updates)
    if reduce in ("amin", "amax", "multiply"):
        reduce_name = "amin" if reduce == "amin" else "amax" if reduce == "amax" else "prod"
        return torch.scatter_reduce(data, dim, indices.to(torch.int64), updates, reduce=reduce_name, include_self=True)
    raise ValueError(f"unsupported scatter reduction {reduce}")

__all__=["scatter"]

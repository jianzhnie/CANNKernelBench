"""Ascend C segment sum with a deterministic 1D/2D native path."""
from __future__ import annotations
from typing import Any

import torch

def unsorted_segment_sum(*args: Any, **kwargs: Any) -> Any:
    data = args[0] if args else kwargs.get("data")
    segment_ids = args[1] if len(args) > 1 else kwargs.get("segment_ids")
    num_segments = args[2] if len(args) > 2 else kwargs.get("num_segments")
    if data is None or data.device.type != "npu":
        raise RuntimeError("Ascend C unsorted_segment_sum require an Ascend NPU")
    if (segment_ids.device == data.device and data.ndim in (1, 2) and segment_ids.ndim == 1
            and segment_ids.shape[0] == data.shape[0] and data.dtype in (torch.float16, torch.float32, torch.int32)):
        from .runtime import launch_unsorted_segment_sum
        return launch_unsorted_segment_sum(data, segment_ids, int(num_segments))
    if segment_ids.device != data.device:
        raise RuntimeError("Ascend C unsorted_segment_sum requires one NPU device")
    shape = (int(num_segments),) + tuple(data.shape[1:])
    output = torch.zeros(shape, dtype=data.dtype, device=data.device)
    index_shape = (data.shape[0],) + (1,) * (data.ndim - 1)
    expanded = segment_ids.reshape(index_shape).expand_as(data)
    return output.scatter_add(0, expanded.to(torch.int64), data)

__all__=["unsorted_segment_sum"]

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
    if not (
        data is not None
        and segment_ids is not None
        and num_segments is not None
        and data.device.type == "npu"
        and segment_ids.device == data.device
        and data.ndim in (1, 2)
        and segment_ids.ndim == 1
        and segment_ids.shape[0] == data.shape[0]
        # The FP32 accumulation kernel is not bit-stable for BF16 rows on
        # CANN 9.2. Keep BF16 segment sums on the NPU reference path.
        and data.dtype in (torch.float16, torch.float32, torch.int32)
    ):
        raise ValueError("Ascend C unsorted_segment_sum supports 1D/2D float16/float32/int32 data")
    from .runtime import launch_unsorted_segment_sum
    return launch_unsorted_segment_sum(data, segment_ids, int(num_segments))

__all__=["unsorted_segment_sum"]

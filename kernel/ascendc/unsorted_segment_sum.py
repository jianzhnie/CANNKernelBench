"""Ascend C segment sum with a deterministic 1D/2D native path."""
from __future__ import annotations
from typing import Any

import torch

from ._composite import run_reference

def unsorted_segment_sum(*args: Any, **kwargs: Any) -> Any:
    data = args[0] if args else kwargs.get("data")
    segment_ids = args[1] if len(args) > 1 else kwargs.get("segment_ids")
    num_segments = args[2] if len(args) > 2 else kwargs.get("num_segments")
    if (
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
        from .runtime import launch_unsorted_segment_sum
        return launch_unsorted_segment_sum(data, segment_ids, int(num_segments))
    from ..torch.indexing import unsorted_segment_sum as reference
    return run_reference(reference, args, kwargs)

__all__=["unsorted_segment_sum"]

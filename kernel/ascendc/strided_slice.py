"""Ascend C strided slice with a native 1D path and safe fallback."""
from __future__ import annotations
from typing import Any

import torch

def strided_slice(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("x")
    begin = args[1] if len(args) > 1 else kwargs.get("begin")
    end = args[2] if len(args) > 2 else kwargs.get("end")
    strides = args[3] if len(args) > 3 else kwargs.get("strides")
    masks = [
        args[index] if len(args) > index else kwargs.get(name, 0)
        for index, name in ((4, "begin_mask"), (5, "end_mask"), (6, "ellipsis_mask"),
                            (7, "shrink_axis_mask"), (8, "new_axis_mask"))
    ]
    if input_values is None or input_values.device.type != "npu":
        raise RuntimeError("Ascend C strided_slice require an Ascend NPU")
    if not (
        input_values is not None
        and input_values.device.type == "npu"
        and input_values.ndim == 1
        and isinstance(begin, (list, tuple))
        and isinstance(end, (list, tuple))
        and isinstance(strides, (list, tuple))
        and len(begin) == len(end) == len(strides) == 1
        and all(mask == 0 for mask in masks)
        and input_values.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.int32)
    ):
        raise ValueError("Ascend C strided_slice supports only a 1D positive-stride slice")
    from .runtime import launch_strided_slice_1d
    return launch_strided_slice_1d(input_values, begin[0], end[0], strides[0])

__all__=["strided_slice"]

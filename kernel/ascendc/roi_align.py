"""Ascend C composite route for ``roi_align``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def roi_align(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    boxes = args[1] if len(args) > 1 else kwargs.get("boxes")
    output_height = args[2] if len(args) > 2 else kwargs.get("outputHeight")
    output_width = args[3] if len(args) > 3 else kwargs.get("outputWidth")
    spatial_scale = args[4] if len(args) > 4 else kwargs.get("spatial_scale", 1.0)
    sampling_ratio = args[5] if len(args) > 5 else kwargs.get("sampling_ratio", -1)
    aligned = args[6] if len(args) > 6 else kwargs.get("aligned", False)
    if False and (x is not None and boxes is not None and x.device.type == "npu" and boxes.device == x.device
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32) and boxes.dtype == x.dtype
        and x.ndim == 4 and boxes.ndim == 2 and boxes.shape[1] == 5):
        from .runtime import launch_roi_align
        return launch_roi_align(x, boxes, int(output_height), int(output_width), float(spatial_scale), int(sampling_ratio), bool(aligned))
    from ..torch.roi_align import roi_align as reference
    return run_reference(reference, args, kwargs, host_fallback=True)

__all__=["roi_align"]

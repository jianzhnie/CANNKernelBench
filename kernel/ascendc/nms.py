"""Ascend C composite route for ``nms``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def nms(*args: Any, **kwargs: Any) -> Any:
    boxes = args[0] if args else kwargs.get("boxes")
    scores = args[1] if len(args) > 1 else kwargs.get("scores")
    threshold = args[2] if len(args) > 2 else kwargs.get("iou_threshold")
    if boxes is not None and scores is not None and boxes.device.type == "npu" and boxes.dtype == torch.float32:
        from .runtime import launch_nms
        return launch_nms(boxes, scores, threshold)
    from ..torch.nms import nms as reference
    return run_reference(reference, args, kwargs)

__all__=["nms"]

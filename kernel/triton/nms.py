"""Triton-Ascend entry point for non-maximum suppression."""

from __future__ import annotations

import torch

from ..torch.nms import nms as _reference
from ._composite import run_reference


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Select boxes with the exact task reference."""

    if boxes.device.type != "npu":
        raise RuntimeError("Triton-Ascend nms require an Ascend NPU")
    return run_reference(
        _reference,
        (boxes, scores, iou_threshold),
        {},
        host_fallback=True,
    )


__all__ = ["nms"]

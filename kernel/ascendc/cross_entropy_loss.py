"""Ascend C composite route for ``cross_entropy_loss``."""

from __future__ import annotations

from typing import Any

import torch


def cross_entropy_loss(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    target = args[1] if len(args) > 1 else kwargs.get("target")
    reduction = args[2] if len(args) > 2 else kwargs.get("reduction", "mean")
    ignore_index = args[3] if len(args) > 3 else kwargs.get("ignore_index", -100)
    if input_values is None or target is None:
        raise TypeError("cross_entropy_loss requires input and target")
    if input_values.device.type != "npu" or target.device != input_values.device:
        raise RuntimeError("Ascend C cross_entropy_loss require an Ascend NPU")
    if input_values.ndim != 2 or target.ndim != 1 or target.shape[0] != input_values.shape[0]:
        raise ValueError("Ascend C cross_entropy_loss expects input [rows, classes] and target [rows]")
    if input_values.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Ascend C cross_entropy_loss supports float16, bfloat16, and float32 input")
    if target.dtype not in (torch.int32, torch.int64):
        raise TypeError("Ascend C cross_entropy_loss supports int32 or int64 target")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("cross_entropy_loss reduction must be mean, sum, or none")
    from .runtime import launch_cross_entropy
    return launch_cross_entropy(input_values, target, reduction, int(ignore_index))


__all__ = ["cross_entropy_loss"]

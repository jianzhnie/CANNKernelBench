"""Ascend C composite route for ``cross_entropy_loss``."""

from __future__ import annotations

from typing import Any

import torch


def cross_entropy_loss(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    target = args[1] if len(args) > 1 else kwargs.get("target")
    reduction = args[2] if len(args) > 2 else kwargs.get("reduction", "mean")
    ignore_index = args[3] if len(args) > 3 else kwargs.get("ignore_index", -100)
    if input_values is None or input_values.device.type != "npu":
        raise RuntimeError("Ascend C cross_entropy_loss require an Ascend NPU")
    from ..torch.losses import _cross_entropy_algebra

    # Use the explicit NPU algebra instead of CANN's fused loss kernels. The
    # latter use reduced-precision accumulation and disagree with the task
    # contract on BF16 and special-value cases.
    target_values = target.to(torch.int64) if target is not None and target.dtype == torch.int32 else target
    return _cross_entropy_algebra(input_values, target_values, reduction, int(ignore_index))


__all__ = ["cross_entropy_loss"]

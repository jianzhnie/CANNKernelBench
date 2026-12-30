"""Ascend C composite route for ``cross_entropy_loss``."""

from __future__ import annotations

from typing import Any

import torch

from ._composite import run_reference


def cross_entropy_loss(*args: Any, **kwargs: Any) -> Any:
    input_values = args[0] if args else kwargs.get("input")
    target = args[1] if len(args) > 1 else kwargs.get("target")
    reduction = args[2] if len(args) > 2 else kwargs.get("reduction", "mean")
    ignore_index = args[3] if len(args) > 3 else kwargs.get("ignore_index", -100)
    if (
        input_values is not None and target is not None
        and input_values.device.type == "npu"
        and target.device == input_values.device
        and input_values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and target.dtype in (torch.int32, torch.int64)
        and input_values.ndim == 2 and target.ndim == 1
        and input_values.numel() < 1_000_000
    ):
        from .runtime import launch_cross_entropy
        return launch_cross_entropy(input_values, target, reduction, int(ignore_index))
    from ..torch.losses import cross_entropy_loss as reference

    # Keep the fallback on the input NPU.  The platform rejects adapters that
    # move NPU tensors to CPU, and the reference implementation already has an
    # NPU algebra/native route for unsupported fused-kernel cases.
    return run_reference(reference, args, kwargs)


__all__ = ["cross_entropy_loss"]

"""Standalone Ascend C implementation for integer greatest common divisor."""

import torch

from ._composite import run_reference


def gcd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Launch the Ascend C Euclidean GCD kernel element by element."""
    first, second = x1, x2
    if first.device.type != "npu" or second.device.type != "npu":
        raise RuntimeError("Ascend C gcd require an Ascend NPU")
    if second.device != first.device:
        raise RuntimeError("Ascend C gcd requires both inputs on the same NPU")
    if first.dtype not in (torch.int16, torch.int32, torch.int64) or second.dtype != first.dtype:
        raise TypeError("Ascend C gcd supports matching int16, int32, or int64 inputs")
    from ..torch.geometry import gcd as reference

    return run_reference(reference, (x1, x2), {})
__all__ = ["gcd"]

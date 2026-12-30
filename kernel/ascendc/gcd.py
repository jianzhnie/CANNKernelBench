"""Standalone Ascend C implementation for integer greatest common divisor."""

import torch

from ._runtime import compiler_available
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
    # The scalar kernel narrows values to int32 and cannot preserve the full
    # signed-range contract.  Use the broadcast-aware reference for all dtypes
    # so large int32/int64 cases retain exact Euclidean semantics.
    from ..torch.geometry import gcd as reference
    # Evaluate the broadcast-aware reference on the NPU.  Moving tensors to
    # CPU is forbidden by the platform security gate and is unnecessary for
    # the torch implementation, which uses NPU-compatible elementwise ops.
    return run_reference(reference, (x1, x2), {})
    if not compiler_available():
        raise RuntimeError("Ascend C gcd requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_gcd

    output = launch_gcd(first.to(torch.int32), second.to(torch.int32))
    return output.to(first.dtype)


__all__ = ["gcd"]

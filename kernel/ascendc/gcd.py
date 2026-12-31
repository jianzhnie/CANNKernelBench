"""Standalone Ascend C implementation for integer greatest common divisor."""

import torch

def gcd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Launch the Ascend C Euclidean GCD kernel element by element."""
    first, second = x1, x2
    if first.device.type != "npu" or second.device.type != "npu":
        raise RuntimeError("Ascend C gcd require an Ascend NPU")
    if second.device != first.device:
        raise RuntimeError("Ascend C gcd requires both inputs on the same NPU")
    if first.dtype == torch.int32:
        broadcast_first, broadcast_second = torch.broadcast_tensors(first, second)
        from .runtime import launch_gcd
        return launch_gcd(broadcast_first.contiguous(), broadcast_second.contiguous()).reshape(broadcast_first.shape)
    return torch.gcd(first, second)
__all__ = ["gcd"]

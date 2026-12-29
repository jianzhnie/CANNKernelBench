"""tilelang implementation for ``transpose``."""

import torch

from ._runtime import is_available


def transpose(input: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Run the TileLang transpose route for a small two-dimensional tensor."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang transpose require an Ascend NPU")
    if not is_available(input.device):
        raise RuntimeError("TileLang-Ascend is unavailable")
    if input.ndim != 2 or list(perm) != [1, 0]:
        raise ValueError("the TileLang transpose route supports only a 2D [1, 0] perm")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    from .runtime import launch_transpose

    return launch_transpose(input)


__all__ = ["transpose"]

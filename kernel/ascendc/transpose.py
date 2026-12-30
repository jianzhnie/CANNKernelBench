"""Ascend C transpose kernel route."""

from __future__ import annotations

import torch

from ._runtime import compiler_available
def transpose(x: torch.Tensor, perm: list[int]) -> torch.Tensor:
    if x.device.type != "npu":
        raise RuntimeError("Ascend C transpose requires an Ascend NPU")
    if list(perm) != [1, 0] or x.ndim != 2:
        raise ValueError("Ascend C transpose supports only a 2D [1, 0] permutation")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Ascend C transpose supports float16, bfloat16, and float32")
    if not compiler_available():
        raise RuntimeError("Ascend C transpose requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_transpose

    return launch_transpose(x)


__all__ = ["transpose"]

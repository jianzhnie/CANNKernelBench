"""Ascend C transpose kernel route."""

from __future__ import annotations

import torch

from ._runtime import compiler_available


def transpose(input: torch.Tensor, perm: list[int]) -> torch.Tensor:
    if input.device.type != "npu":
        raise RuntimeError("Ascend C transpose requires an Ascend NPU")
    if list(perm) != [1, 0] or input.ndim != 2:
        raise ValueError("Ascend C transpose supports only a 2D [1, 0] permutation")
    if not compiler_available():
        raise RuntimeError("Ascend C transpose requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_transpose

    return launch_transpose(input)


__all__ = ["transpose"]

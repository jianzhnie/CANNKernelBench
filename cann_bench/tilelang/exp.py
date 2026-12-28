"""tilelang implementation for ``exp``."""

import torch
from ._runtime import *


def exp(
    input: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Compute the generalized exponential with a standalone TileLang kernel."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang-Ascend level 1 operators require an Ascend NPU")
    from .runtime import launch_exp

    return launch_exp(input, base, scale, shift)


__all__ = ["exp"]

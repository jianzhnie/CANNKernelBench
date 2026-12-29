"""ascendc implementation for ``swi_glu``."""

import torch
from ._runtime import _canonical_input


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run Ascend C SwiGLU while preserving the CANNBench input contract."""
    if input.device.type != "npu":
        raise RuntimeError("Ascend C level 1 operators require an Ascend NPU")
    canonical, normalized_dim = _canonical_input(input, dim)
    first, second = canonical.chunk(2, dim=-1)
    from .runtime import launch_swi_glu

    result = launch_swi_glu(first, second)
    if normalized_dim != input.ndim - 1:
        result = result.movedim(-1, normalized_dim)
    return result


__all__ = ["swi_glu"]

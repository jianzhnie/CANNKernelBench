"""tilelang implementation for ``swi_glu``."""

import torch

from ._runtime import canonical_input


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute official SiLU-first SwiGLU with a standalone TileLang kernel."""
    if input.device.type != "npu":
        raise RuntimeError("TileLang-Ascend level 1 operators require an Ascend NPU")
    canonical, normalized_dim = canonical_input(input, dim)
    first_values, second_values = canonical.chunk(2, dim=-1)
    from .runtime import launch_swi_glu

    output = launch_swi_glu(first_values, second_values)
    if normalized_dim != input.ndim - 1:
        output = output.movedim(-1, normalized_dim)
    return output


__all__ = ["swi_glu"]

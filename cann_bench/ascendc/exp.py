"""ascendc implementation for ``exp``."""

import torch

from ._runtime import compiler_available


def exp(
    input: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Run the standalone Ascend C generalized exponential kernel."""
    if input.device.type != "npu":
        raise RuntimeError("Ascend C level 1 operators require an Ascend NPU")
    if not compiler_available():
        raise RuntimeError("Ascend C exp requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_exp

    return launch_exp(input, base, scale, shift)


__all__ = ["exp"]

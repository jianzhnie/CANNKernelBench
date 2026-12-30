"""Ascend C transpose kernel route."""

from __future__ import annotations

import torch

from ._runtime import compiler_available
from ._composite import run_reference


def transpose(x: torch.Tensor, perm: list[int]) -> torch.Tensor:
    if x.device.type != "npu":
        raise RuntimeError("Ascend C transpose requires an Ascend NPU")
    if x.ndim == 2 and int(x.numel()) > 5_000_000:
        from ..torch.transpose import transpose as reference

        return run_reference(reference, (x, perm), {})
    if list(perm) != [1, 0] or x.ndim != 2:
        from ..torch.transpose import transpose as reference
        return run_reference(reference, (x, perm), {}, host_fallback=True)
    if not compiler_available():
        raise RuntimeError("Ascend C transpose requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_transpose

    return launch_transpose(x)


__all__ = ["transpose"]

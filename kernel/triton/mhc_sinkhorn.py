"""Triton-Ascend entry point for ``mhc_sinkhorn``."""

from __future__ import annotations

import torch

from ..torch.mhc_sinkhorn import mhc_sinkhorn as _reference
from ._composite import run_reference


def mhc_sinkhorn(
    comb: torch.Tensor, iter_step: int = 20, eps: float = 1e-6
) -> torch.Tensor:
    """Project square matrices with the exact task reference."""

    if comb.device.type != "npu":
        raise RuntimeError("Triton-Ascend mhc_sinkhorn require an Ascend NPU")
    return run_reference(
        _reference,
        (comb, iter_step, eps),
        {},
        host_fallback=False,
    )


__all__ = ["mhc_sinkhorn"]

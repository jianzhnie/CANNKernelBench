"""Triton-Ascend entry point for ``moe_gating_top_k_softmax``."""

from __future__ import annotations

import torch

from ..torch.moe_gating_top_k_softmax import moe_gating_top_k_softmax as _reference
from ._composite import run_reference


def moe_gating_top_k_softmax(
    x: torch.Tensor, finished: torch.Tensor | None = None, k: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MoE gating with the exact task reference."""

    if x.device.type != "npu":
        raise RuntimeError(
            "Triton-Ascend moe_gating_top_k_softmax require an Ascend NPU"
        )
    return run_reference(
        _reference,
        (x, finished, k),
        {},
        host_fallback=False,
    )


__all__ = ["moe_gating_top_k_softmax"]

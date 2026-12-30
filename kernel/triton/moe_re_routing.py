"""Triton-Ascend entry point for ``moe_re_routing``."""

from __future__ import annotations

import torch

from ..torch.moe_re_routing import moe_re_routing as _reference
from ._composite import run_reference


def moe_re_routing(
    tokens: torch.Tensor,
    expert_token_num_per_rank: torch.Tensor,
    per_token_scales: torch.Tensor | None = None,
    expert_token_num_type: int = 1,
    idx_type: int = 0,
):
    """Reorder rank-major tokens with the exact task reference."""

    if tokens.device.type != "npu":
        raise RuntimeError("Triton-Ascend moe_re_routing require an Ascend NPU")
    return run_reference(
        _reference,
        (
            tokens,
            expert_token_num_per_rank,
            per_token_scales,
            expert_token_num_type,
            idx_type,
        ),
        {},
        host_fallback=False,
    )


__all__ = ["moe_re_routing"]

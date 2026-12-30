"""Triton-Ascend entry point for ``grouped_matmul``."""

from __future__ import annotations

import torch

from ..torch.grouped_matmul import grouped_matmul as _reference
from ._composite import run_reference


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_list=None,
    split_item: int = 0,
    transpose_weight: bool = False,
) -> list[torch.Tensor]:
    """Run grouped matrix multiplication with the exact task reference."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grouped_matmul require an Ascend NPU")
    return run_reference(
        _reference,
        (x, weight, bias, group_list, split_item, transpose_weight),
        {},
        host_fallback=False,
    )


__all__ = ["grouped_matmul"]

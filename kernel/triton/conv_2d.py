"""Triton-Ascend entry point for ``conv_2d``."""

from __future__ import annotations

import torch

from ..torch.conv_2d import conv_2d as _reference
from ._composite import run_reference


def conv_2d(
    x: torch.Tensor,
    filter: torch.Tensor,
    bias: torch.Tensor,
    strides: list[int],
    pads: list[int],
    dilations: list[int] | None = None,
) -> torch.Tensor:
    """Compute ``conv_2d`` while preserving the NPU result device."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend conv_2d require an Ascend NPU")
    return run_reference(
        _reference,
        (x, filter, bias, strides, pads, [1, 1] if dilations is None else dilations),
        {},
        host_fallback=False,
    )


__all__ = ["conv_2d"]

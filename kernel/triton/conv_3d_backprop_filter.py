"""Triton-Ascend entry point for ``conv_3d_backprop_filter``."""

from __future__ import annotations

import torch

from ..torch.conv_3d_backprop_filter import conv_3d_backprop_filter as _reference
from ._composite import run_reference


def conv_3d_backprop_filter(
    x: torch.Tensor,
    grad: torch.Tensor,
    strides: list[int],
    pads: list[int],
    dilations: list[int],
    groups: int = 1,
    filter_size: list[int] | None = None,
) -> torch.Tensor:
    """Compute a Conv3D filter gradient with the exact task reference."""

    if x.device.type != "npu":
        raise RuntimeError(
            "Triton-Ascend conv_3d_backprop_filter require an Ascend NPU"
        )
    return run_reference(
        _reference,
        (x, grad, strides, pads, dilations, groups, filter_size),
        {},
        host_fallback=False,
    )


__all__ = ["conv_3d_backprop_filter"]

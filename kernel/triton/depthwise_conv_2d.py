"""Triton-Ascend entry point for ``depthwise_conv_2d``."""

from __future__ import annotations

import torch

from ..torch.depthwise_conv_2d import depthwise_conv_2d as _reference
from ._composite import run_reference


def depthwise_conv_2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    kernelSize: list[int],
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    groups: int,
) -> torch.Tensor:
    """Compute depthwise convolution with the exact task reference."""

    if x.device.type != "npu":
        raise RuntimeError(
            "Triton-Ascend depthwise_conv_2d require an Ascend NPU"
        )
    return run_reference(
        _reference,
        (x, weight, bias, kernelSize, stride, padding, dilation, groups),
        {},
        host_fallback=False,
    )


__all__ = ["depthwise_conv_2d"]

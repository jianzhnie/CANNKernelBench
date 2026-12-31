"""Triton-Ascend entry point for ``conv_3d_backprop_filter``."""

from __future__ import annotations

import torch


def conv_3d_backprop_filter(
    x: torch.Tensor,
    grad: torch.Tensor,
    strides: list[int],
    pads: list[int],
    dilations: list[int],
    groups: int = 1,
    filter_size: list[int] | None = None,
) -> torch.Tensor:
    """Compute a Conv3D filter gradient with NPU's autograd primitive."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend conv_3d_backprop_filter require an Ascend NPU")
    if filter_size is None:
        raise ValueError("filter_size is required")
    if len(strides) != 3 or len(dilations) != 3 or len(pads) != 6:
        raise ValueError("strides/dilations must have length 3 and pads length 6")
    if x.ndim != 5 or grad.ndim != 5 or groups <= 0:
        raise ValueError("x and grad must be rank-5 tensors and groups positive")
    if any(t.device != x.device for t in (grad,)):
        raise ValueError("x and grad must be on the same NPU")
    output_dtype = x.dtype
    work_x = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    work_grad = grad.float() if grad.dtype in (torch.float16, torch.bfloat16) else grad
    padded = torch.nn.functional.pad(
        work_x,
        (int(pads[4]), int(pads[5]), int(pads[2]), int(pads[3]), int(pads[0]), int(pads[1])),
    )
    result = torch.nn.grad.conv3d_weight(
        padded,
        tuple(int(size) for size in filter_size),
        work_grad,
        stride=tuple(int(value) for value in strides),
        padding=(0, 0, 0),
        dilation=tuple(int(value) for value in dilations),
        groups=int(groups),
    )
    return result.to(output_dtype)


__all__ = ["conv_3d_backprop_filter"]

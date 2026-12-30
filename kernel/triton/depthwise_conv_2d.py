"""Native NPU implementation for ``depthwise_conv_2d``."""

import torch
import torch.nn.functional as functional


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
    """Compute depthwise convolution directly on the NPU."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend depthwise_conv_2d require an Ascend NPU")
    if len(kernelSize) != 2 or len(stride) != 2 or len(padding) != 2 or len(dilation) != 2:
        raise ValueError("kernelSize, stride, padding and dilation must have length two")
    output_dtype = x.dtype
    work_x, work_weight, work_bias = x, weight, bias
    if x.dtype in (torch.float16, torch.bfloat16):
        work_x = x.to(torch.float32)
        work_weight = weight.to(torch.float32)
        work_bias = bias.to(torch.float32)
    result = functional.conv2d(
        work_x,
        work_weight.unsqueeze(1),
        work_bias,
        stride=tuple(stride),
        padding=tuple(padding),
        dilation=tuple(dilation),
        groups=groups,
    )
    return result.to(output_dtype)


__all__ = ["depthwise_conv_2d"]

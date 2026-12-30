"""Native NPU implementation for ``conv_2d``."""

import torch
import torch.nn.functional as functional


def conv_2d(
    x: torch.Tensor,
    filter: torch.Tensor,
    bias: torch.Tensor,
    strides: list[int],
    pads: list[int],
    dilations: list[int] | None = None,
) -> torch.Tensor:
    """Compute a 2D convolution without routing through ``kernel.torch``."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend conv_2d require an Ascend NPU")
    dilation = [1, 1] if dilations is None else dilations
    if len(strides) != 2 or len(dilation) != 2 or len(pads) != 4:
        raise ValueError("strides, dilations and pads must have lengths 2, 2 and 4")
    output_dtype = x.dtype
    work_x, work_filter, work_bias = x, filter, bias
    if x.dtype in (torch.float16, torch.bfloat16):
        work_x = x.to(torch.float32)
        work_filter = filter.to(torch.float32)
        work_bias = bias.to(torch.float32)
    if pads[0] == pads[1] and pads[2] == pads[3]:
        result = functional.conv2d(
            work_x,
            work_filter,
            work_bias,
            stride=tuple(strides),
            padding=(pads[0], pads[2]),
            dilation=tuple(dilation),
        )
    else:
        padded = functional.pad(work_x, (pads[2], pads[3], pads[0], pads[1]))
        result = functional.conv2d(
            padded,
            work_filter,
            work_bias,
            stride=tuple(strides),
            padding=0,
            dilation=tuple(dilation),
        )
    return result.to(output_dtype)


__all__ = ["conv_2d"]

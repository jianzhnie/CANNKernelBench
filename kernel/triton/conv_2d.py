"""Native Triton implementation for ``conv_2d``."""

import torch

from ._convolution import conv2d_kernel, triton


def conv_2d(
    x: torch.Tensor,
    filter: torch.Tensor,
    bias: torch.Tensor,
    strides: list[int],
    pads: list[int],
    dilations: list[int] | None = None,
) -> torch.Tensor:
    """Compute an NCHW convolution with a direct Triton kernel."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend conv_2d requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 4 or filter.ndim != 4 or bias.ndim != 1:
        raise ValueError("x, filter and bias must have ranks 4, 4 and 1")
    if len(strides) != 2 or len(pads) != 4:
        raise ValueError("strides must have two entries and pads four entries")
    dilations = [1, 1] if dilations is None else dilations
    if len(dilations) != 2:
        raise ValueError("dilations must have two entries")
    if any(value <= 0 for value in strides + dilations) or any(value < 0 for value in pads):
        raise ValueError("strides and dilations must be positive and pads non-negative")
    batch, input_channels, input_height, input_width = x.shape
    output_channels, filter_channels, filter_height, filter_width = filter.shape
    if filter_channels != input_channels or bias.shape != (output_channels,):
        raise ValueError("filter and bias shapes do not match x")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("conv_2d supports float16, bfloat16 and float32")
    if filter.dtype != x.dtype or bias.dtype != x.dtype:
        raise ValueError("x, filter and bias must use the same dtype")
    stride_h, stride_w = strides
    dilation_h, dilation_w = dilations
    pad_top, pad_bottom, pad_left, pad_right = pads
    output_height = (
        input_height + pad_top + pad_bottom - dilation_h * (filter_height - 1) - 1
    ) // stride_h + 1
    output_width = (
        input_width + pad_left + pad_right - dilation_w * (filter_width - 1) - 1
    ) // stride_w + 1
    if output_height <= 0 or output_width <= 0:
        raise ValueError("convolution parameters produce an empty output")
    output = torch.empty(
        (batch, output_channels, output_height, output_width),
        dtype=x.dtype,
        device=x.device,
    )
    block_size = 128
    total = output.numel()
    conv2d_kernel[(triton.cdiv(total, block_size),)](
        x.contiguous(),
        filter.contiguous(),
        bias.contiguous(),
        output,
        total,
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_top,
        pad_left,
        KERNEL_H=filter_height,
        KERNEL_W=filter_width,
        BLOCK_SIZE=block_size,
    )
    return output


__all__ = ["conv_2d"]

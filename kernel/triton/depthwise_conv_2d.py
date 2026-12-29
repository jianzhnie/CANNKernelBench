"""Native Triton implementation for ``depthwise_conv_2d``."""

import torch

from ._convolution import depthwise_conv2d_kernel, triton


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
    """Compute a channel-wise NCHW convolution with a Triton kernel."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend depthwise_conv_2d requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 4 or weight.ndim != 3 or bias.ndim != 1:
        raise ValueError("x, weight and bias must have ranks 4, 3 and 1")
    if len(kernelSize) != 2 or len(stride) != 2 or len(padding) != 2 or len(dilation) != 2:
        raise ValueError("kernelSize, stride, padding and dilation must have two entries")
    batch, channels, input_height, input_width = x.shape
    if groups != channels or weight.shape != (channels, *kernelSize) or bias.shape != (channels,):
        raise ValueError("depthwise shapes require groups and weight channels to equal x channels")
    if any(value <= 0 for value in kernelSize + stride + dilation) or any(
        value < 0 for value in padding
    ):
        raise ValueError("kernelSize, stride and dilation must be positive")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("depthwise_conv_2d supports float16, bfloat16 and float32")
    if weight.dtype != x.dtype or bias.dtype != x.dtype:
        raise ValueError("x, weight and bias must use the same dtype")
    kernel_height, kernel_width = kernelSize
    stride_h, stride_w = stride
    pad_h, pad_w = padding
    dilation_h, dilation_w = dilation
    output_height = (
        input_height + 2 * pad_h - dilation_h * (kernel_height - 1) - 1
    ) // stride_h + 1
    output_width = (
        input_width + 2 * pad_w - dilation_w * (kernel_width - 1) - 1
    ) // stride_w + 1
    if output_height <= 0 or output_width <= 0:
        raise ValueError("convolution parameters produce an empty output")
    output = torch.empty(
        (batch, channels, output_height, output_width), dtype=x.dtype, device=x.device
    )
    block_size = 128
    total = output.numel()
    depthwise_conv2d_kernel[(triton.cdiv(total, block_size),)](
        x.contiguous(),
        weight.contiguous(),
        bias.contiguous(),
        output,
        total,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_h,
        pad_w,
        KERNEL_H=kernel_height,
        KERNEL_W=kernel_width,
        BLOCK_SIZE=block_size,
    )
    return output


__all__ = ["depthwise_conv_2d"]

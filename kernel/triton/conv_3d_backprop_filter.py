"""Native Triton implementation for ``conv_3d_backprop_filter``."""

import torch

from ._conv3d import conv3d_backprop_filter_kernel, triton


def conv_3d_backprop_filter(
    x: torch.Tensor,
    grad: torch.Tensor,
    strides: list[int],
    pads: list[int],
    dilations: list[int],
    groups: int = 1,
    filter_size: list[int] | None = None,
) -> torch.Tensor:
    """Compute a grouped Conv3D filter gradient with a direct Triton kernel."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend conv_3d_backprop_filter requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if filter_size is None or x.ndim != 5 or grad.ndim != 5:
        raise ValueError("x, grad and filter_size are required")
    if len(strides) != 3 or len(dilations) != 3 or len(pads) != 6 or len(filter_size) != 5:
        raise ValueError("invalid Conv3D attribute lengths")
    batches, input_channels, input_depth, input_height, input_width = x.shape
    output_channels, channels_per_group, kernel_depth, kernel_height, kernel_width = filter_size
    if groups <= 0 or input_channels != channels_per_group * groups:
        raise ValueError("groups and filter_size do not match input channels")
    if output_channels % groups or grad.shape[1] != output_channels:
        raise ValueError("groups and grad output channels are inconsistent")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or grad.dtype != x.dtype:
        raise ValueError("x and grad must use the same floating dtype")
    if any(value <= 0 for value in strides + dilations) or any(value < 0 for value in pads):
        raise ValueError("strides and dilations must be positive and pads non-negative")
    stride_d, stride_h, stride_w = strides
    dilation_d, dilation_h, dilation_w = dilations
    pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right = pads
    output_depth = (
        input_depth + pad_front + pad_back - dilation_d * (kernel_depth - 1) - 1
    ) // stride_d + 1
    output_height = (
        input_height + pad_top + pad_bottom - dilation_h * (kernel_height - 1) - 1
    ) // stride_h + 1
    output_width = (
        input_width + pad_left + pad_right - dilation_w * (kernel_width - 1) - 1
    ) // stride_w + 1
    if tuple(grad.shape[2:]) != (output_depth, output_height, output_width):
        raise ValueError("grad spatial shape does not match Conv3D attributes")
    output = torch.empty(tuple(filter_size), dtype=x.dtype, device=x.device)
    total_filters = output.numel()
    conv3d_backprop_filter_kernel[(total_filters,)](
        x.contiguous(),
        grad.contiguous(),
        output,
        total_filters,
        batches,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_channels,
        output_depth,
        output_height,
        output_width,
        channels_per_group,
        kernel_depth,
        kernel_height,
        kernel_width,
        groups,
        stride_d,
        stride_h,
        stride_w,
        dilation_d,
        dilation_h,
        dilation_w,
        pad_front,
        pad_top,
        pad_left,
        BLOCK_SIZE=128,
    )
    return output


__all__ = ["conv_3d_backprop_filter"]

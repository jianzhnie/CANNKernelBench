"""Native Triton implementation for ``dilation_2d``."""

import torch

from ._geometry import dilation_2d_kernel, triton


def dilation_2d(
    x: torch.Tensor,
    filter: torch.Tensor,
    strides: list[int],
    rates: list[int],
    padding_mode: str = "SAME",
    pads: list[int] | None = None,
    ceil_mode: bool = False,
    data_format: str = "NHWC",
) -> torch.Tensor:
    """Compute 2D morphological dilation with a tiled Triton kernel."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend dilation_2d requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if data_format not in ("NHWC", "NCHW") or x.ndim != 4:
        raise ValueError("x must be rank-4 NHWC or NCHW")
    if len(strides) != 4 or len(rates) != 4 or strides[0] != 1 or strides[3] != 1:
        raise ValueError("strides and rates must use four entries with unit outer axes")
    if rates[0] != 1 or rates[3] != 1 or any(value <= 0 for value in strides + rates):
        raise ValueError("strides and rates must be positive")
    if filter.ndim != 3 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("filter and x must be floating point tensors with valid ranks")
    if filter.dtype != x.dtype:
        raise ValueError("filter and x must have the same dtype")
    if data_format == "NHWC":
        values = x.permute(0, 3, 1, 2).contiguous()
        weights = filter.permute(2, 0, 1).contiguous()
    else:
        values = x.contiguous()
        weights = filter.contiguous()
    batch, channels, input_height, input_width = values.shape
    filter_height, filter_width = weights.shape[1:]
    stride_h, stride_w = strides[1], strides[2]
    rate_h, rate_w = rates[1], rates[2]
    effective_height = (filter_height - 1) * rate_h + 1
    effective_width = (filter_width - 1) * rate_w + 1
    explicit_pads = pads or [0, 0, 0, 0]
    if padding_mode == "SAME":
        output_height = (input_height + stride_h - 1) // stride_h
        output_width = (input_width + stride_w - 1) // stride_w
        total_pad_h = max((output_height - 1) * stride_h + effective_height - input_height, 0)
        total_pad_w = max((output_width - 1) * stride_w + effective_width - input_width, 0)
        pad_top = total_pad_h // 2
        pad_left = total_pad_w // 2
    elif padding_mode == "VALID":
        pad_top = pad_left = 0
        output_height = (input_height - effective_height) // stride_h + 1
        output_width = (input_width - effective_width) // stride_w + 1
    else:
        pad_top, _, pad_left, _ = explicit_pads
        if ceil_mode:
            output_height = (
                input_height
                + explicit_pads[0]
                + explicit_pads[1]
                - effective_height
                + stride_h
                - 1
            ) // stride_h + 1
            output_width = (
                input_width
                + explicit_pads[2]
                + explicit_pads[3]
                - effective_width
                + stride_w
                - 1
            ) // stride_w + 1
        else:
            output_height = (
                input_height
                + explicit_pads[0]
                + explicit_pads[1]
                - effective_height
            ) // stride_h + 1
            output_width = (
                input_width
                + explicit_pads[2]
                + explicit_pads[3]
                - effective_width
            ) // stride_w + 1
    if output_height <= 0 or output_width <= 0:
        raise ValueError("padding and filter produce an empty output")
    output = torch.empty(
        (batch, channels, output_height, output_width), dtype=x.dtype, device=x.device
    )
    total = output.numel()
    block_size = 256
    dilation_2d_kernel[(triton.cdiv(total, block_size),)](
        values,
        weights,
        output,
        total,
        channels,
        input_height,
        input_width,
        output_height,
        output_width,
        stride_h,
        stride_w,
        rate_h,
        rate_w,
        pad_top,
        pad_left,
        FILTER_H=filter_height,
        FILTER_W=filter_width,
        BLOCK_SIZE=block_size,
    )
    return output.permute(0, 2, 3, 1).contiguous() if data_format == "NHWC" else output


__all__ = ["dilation_2d"]

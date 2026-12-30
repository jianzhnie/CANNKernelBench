"""Native NPU implementation for ``dilation_2d``."""

import torch
import torch.nn.functional as functional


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
    """Compute morphological dilation with NPU tensor primitives."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend dilation_2d require an Ascend NPU")
    if data_format == "NHWC":
        x = x.permute(0, 3, 1, 2)
        filter = filter.permute(2, 0, 1)
    if len(strides) != 4 or len(rates) != 4:
        raise ValueError("strides and rates must describe NHWC layout")
    pads = [0, 0, 0, 0] if pads is None else pads
    if len(pads) != 4:
        raise ValueError("pads must have four values")
    batch, channels, in_h, in_w = x.shape
    filter_h, filter_w = filter.shape[1:]
    stride_h, stride_w = strides[1], strides[2]
    rate_h, rate_w = rates[1], rates[2]
    effective_h = (filter_h - 1) * rate_h + 1
    effective_w = (filter_w - 1) * rate_w + 1
    if padding_mode == "SAME":
        out_h = (in_h + stride_h - 1) // stride_h
        out_w = (in_w + stride_w - 1) // stride_w
        total_h = max((out_h - 1) * stride_h + effective_h - in_h, 0)
        total_w = max((out_w - 1) * stride_w + effective_w - in_w, 0)
        padding = (total_w // 2, total_w - total_w // 2, total_h // 2, total_h - total_h // 2)
        x = functional.pad(x, padding, value=float("-inf"))
    else:
        if sum(pads) > 0:
            x = functional.pad(x, (pads[2], pads[3], pads[0], pads[1]), value=float("-inf"))
        out_h = (x.shape[2] - effective_h + stride_h) // stride_h
        out_w = (x.shape[3] - effective_w + stride_w) // stride_w
        if padding_mode != "VALID" and ceil_mode:
            out_h = (x.shape[2] - effective_h + stride_h - 1) // stride_h + 1
            out_w = (x.shape[3] - effective_w + stride_w - 1) // stride_w + 1
    patches = functional.unfold(
        x,
        kernel_size=(filter_h, filter_w),
        dilation=(rate_h, rate_w),
        stride=(stride_h, stride_w),
    )
    patches = patches.reshape(batch, channels, filter_h, filter_w, out_h, out_w)
    expanded = filter.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    result = (patches + expanded).amax(dim=(2, 3))
    return result.permute(0, 2, 3, 1) if data_format == "NHWC" else result


__all__ = ["dilation_2d"]

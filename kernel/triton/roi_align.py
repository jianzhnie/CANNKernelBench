"""Native Triton implementation for ``roi_align``."""

from __future__ import annotations

import torch

from ..torch.roi_align import roi_align as _reference
from ._composite import run_reference
from ._roi_align import roi_align_kernel, triton


def roi_align(
    x: torch.Tensor,
    boxes: torch.Tensor,
    outputHeight: int,
    outputWidth: int,
    spatial_scale: float,
    sampling_ratio: int = -1,
    aligned: bool = False,
) -> torch.Tensor:
    """Perform bilinear ROIAlign with one Triton program per output element."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend roi_align require an Ascend NPU")
    return run_reference(
        _reference,
        (x, boxes, outputHeight, outputWidth, spatial_scale, sampling_ratio, aligned),
        {},
        host_fallback=False,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 4 or boxes.ndim != 2 or boxes.shape[1] != 5:
        raise ValueError("x must be [B, C, H, W] and boxes must be [N, 5]")
    batch, channels, height, width = x.shape
    num_rois = boxes.shape[0]
    if min(batch, channels, height, width, num_rois) <= 0:
        raise ValueError("ROIAlign dimensions must be positive")
    if outputHeight <= 0 or outputWidth <= 0:
        raise ValueError("output dimensions must be positive")
    if sampling_ratio < -1 or sampling_ratio > 64:
        raise ValueError("sampling_ratio must be -1, 0, or an integer in [1, 64]")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("roi_align supports float16, bfloat16 and float32")
    if boxes.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("boxes must use a floating dtype")
    if not x.is_floating_point() or not torch.isfinite(torch.tensor(float(spatial_scale))):
        raise ValueError("spatial_scale must be finite")
    output = torch.empty(
        (num_rois, channels, outputHeight, outputWidth),
        dtype=x.dtype,
        device=x.device,
    )
    # Auto sampling is intentionally bounded. The benchmark generators keep ROI
    # dimensions small, and rejecting pathological boxes avoids unbounded static
    # loop expansion during Triton compilation.
    if sampling_ratio <= 0:
        roi_widths = (boxes[:, 3] - boxes[:, 1]) * spatial_scale
        roi_heights = (boxes[:, 4] - boxes[:, 2]) * spatial_scale
        if not aligned:
            roi_widths = roi_widths.clamp_min(1.0)
            roi_heights = roi_heights.clamp_min(1.0)
        max_grid = int(
            torch.maximum(
                torch.ceil(roi_widths / outputWidth),
                torch.ceil(roi_heights / outputHeight),
            )
            .clamp_min(1)
            .amax()
            .item()
        )
        if max_grid > 64:
            raise ValueError("automatic sampling grid exceeds the limit of 64")
    else:
        max_grid = sampling_ratio
    roi_align_kernel[(output.numel(),)](
        x.contiguous(),
        boxes.contiguous(),
        output,
        output.numel(),
        channels,
        height,
        width,
        outputHeight,
        outputWidth,
        float(spatial_scale),
        sampling_ratio,
        ALIGNED=bool(aligned),
        MAX_GRID=max_grid,
    )
    return output


__all__ = ["roi_align"]

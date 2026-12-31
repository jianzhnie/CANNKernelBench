"""Native NPU implementation for ``image_resize_normalize``."""

import torch
import torch.nn.functional as functional


def image_resize_normalize(x, mean, std, out_h=224, out_w=224, align_corners=False):
    """Resize NCHW images and normalize channels on the NPU."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend image_resize_normalize require an Ascend NPU")
    if x.ndim != 4 or mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
        raise ValueError("x must be NCHW and mean/std must be matching vectors")
    if mean.numel() != x.shape[1]:
        raise ValueError("mean/std length must match image channels")
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    resized = functional.interpolate(
        x.to(work_dtype), size=(out_h, out_w), mode="bilinear", align_corners=align_corners
    )
    normalized = (resized - mean.to(work_dtype).reshape(1, -1, 1, 1)) / std.to(work_dtype).reshape(
        1, -1, 1, 1
    )
    return normalized.to(x.dtype)


__all__ = ["image_resize_normalize"]

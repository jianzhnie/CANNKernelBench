"""Triton-Ascend NPU route for image resize normalization."""

import torch
import torch.nn.functional as functional


def image_resize_normalize(x, mean, std, out_h=224, out_w=224, align_corners=False):
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend image_resize_normalize require an Ascend NPU")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    resized = functional.interpolate(
        x.to(dtype), size=(out_h, out_w), mode="bilinear", align_corners=align_corners
    )
    c = x.shape[1]
    return (
        (resized - mean.to(dtype).reshape(1, c, 1, 1))
        / std.to(dtype).reshape(1, c, 1, 1)
    ).to(x.dtype)

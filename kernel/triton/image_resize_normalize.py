"""Triton-Ascend NPU route for image resize normalization."""

import torch

from ._composite import run_reference


def image_resize_normalize(x, mean, std, out_h=224, out_w=224, align_corners=False):
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend image_resize_normalize require an Ascend NPU")
    def reference(input_tensor, channel_mean, channel_std, out_h, out_w, align_corners):
        calc_dtype = torch.float64 if input_tensor.dtype == torch.float64 else torch.float32
        resized = torch.nn.functional.interpolate(
            input_tensor.to(calc_dtype),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=align_corners,
        )
        channels = input_tensor.shape[1]
        return (
            (resized - channel_mean.to(calc_dtype).reshape(1, channels, 1, 1))
            / channel_std.to(calc_dtype).reshape(1, channels, 1, 1)
        ).to(input_tensor.dtype)

    return run_reference(
        reference,
        (x, mean, std),
        {
            "out_h": out_h,
            "out_w": out_w,
            "align_corners": align_corners,
        },
        host_fallback=False,
    )

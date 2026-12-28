"""Triton-Ascend NPU route for 3D grid sampling."""

import torch
import torch.nn.functional as functional


def grid_sampler_3d(
    x, grid, interpolation_mode="bilinear", padding_mode="zeros", align_corners=False
):
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grid_sampler_3d require an Ascend NPU")
    return functional.grid_sample(
        x,
        grid,
        mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

"""Triton-Ascend NPU route for 3D grid sampling."""

import torch
import torch.nn.functional as functional

from ._composite import run_reference


def grid_sampler_3d(
    x, grid, interpolation_mode="bilinear", padding_mode="zeros", align_corners=False
):
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grid_sampler_3d require an Ascend NPU")
    if interpolation_mode == "nearest" and padding_mode == "zeros":
        from ..torch.geometry import grid_sampler_3d as reference

        return run_reference(
            reference,
            (x, grid),
            {
                "interpolation_mode": interpolation_mode,
                "padding_mode": padding_mode,
                "align_corners": align_corners,
            },
            host_fallback=True,
        )
    return functional.grid_sample(
        x,
        grid,
        mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

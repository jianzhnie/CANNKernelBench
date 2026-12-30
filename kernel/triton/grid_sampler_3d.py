"""Triton-Ascend NPU route for 3D grid sampling."""

from ._composite import run_reference


def grid_sampler_3d(
    x, grid, interpolation_mode="bilinear", padding_mode="zeros", align_corners=False
):
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grid_sampler_3d require an Ascend NPU")
    from ..torch.geometry import grid_sampler_3d as reference

    return run_reference(
        reference,
        (x, grid),
        {
            "interpolation_mode": interpolation_mode,
            "padding_mode": padding_mode,
            "align_corners": align_corners,
        },
        host_fallback=False,
    )

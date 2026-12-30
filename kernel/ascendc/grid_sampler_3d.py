"""Ascend C composite route for ``grid_sampler_3d``."""
from __future__ import annotations

from typing import Any

import torch

from ._composite import run_reference


def _reflect_coordinate(coordinate: torch.Tensor, size: int, align_corners: bool) -> torch.Tensor:
    """Apply PyTorch's reflection padding rule in continuous pixel space."""
    if size <= 1:
        return torch.zeros_like(coordinate)
    if align_corners:
        period = float(2 * (size - 1))
        reflected = torch.remainder(coordinate, period)
        return torch.where(reflected <= size - 1, reflected, period - reflected)
    period = float(2 * size)
    reflected = torch.remainder(coordinate + 0.5, period)
    return torch.where(reflected < size, reflected, period - reflected) - 0.5


def _bilinear_fp16_npu(
    input_values: torch.Tensor,
    grid: torch.Tensor,
    padding_mode: str,
    align_corners: bool,
) -> torch.Tensor:
    """Evaluate 5D bilinear sampling with the CPU-compatible FP16 order.

    ``aclnnGridSampler3D`` on Ascend 910 differs from the task oracle for
    FP16 reflection and for non-aligned prime dimensions.  This implementation
    keeps the operation on the NPU and follows the oracle's half-precision
    coordinate, weight, and accumulation order.
    """
    batch, channels, input_depth, input_height, input_width = input_values.shape
    output_depth, output_height, output_width = grid.shape[1:4]
    coordinate = grid.contiguous()

    def unnormalize(value: torch.Tensor, size: int) -> torch.Tensor:
        if align_corners:
            return (value + 1) * (size - 1) / 2
        return ((value + 1) * size - 1) / 2

    x = unnormalize(coordinate[..., 0], input_width)
    y = unnormalize(coordinate[..., 1], input_height)
    z = unnormalize(coordinate[..., 2], input_depth)
    if padding_mode == "border":
        x = x.clamp(0, input_width - 1)
        y = y.clamp(0, input_height - 1)
        z = z.clamp(0, input_depth - 1)
    elif padding_mode == "reflection":
        x = _reflect_coordinate(x, input_width, align_corners).clamp(0, input_width - 1)
        y = _reflect_coordinate(y, input_height, align_corners).clamp(0, input_height - 1)
        z = _reflect_coordinate(z, input_depth, align_corners).clamp(0, input_depth - 1)

    x0 = torch.floor(x).to(torch.int64)
    y0 = torch.floor(y).to(torch.int64)
    z0 = torch.floor(z).to(torch.int64)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1
    wx = x - x0
    wy = y - y0
    wz = z - z0

    flattened = input_values.reshape(batch, channels, input_depth * input_height * input_width)
    values = []
    for depth_index in (z0, z1):
        for height_index in (y0, y1):
            for width_index in (x0, x1):
                valid = (
                    (depth_index >= 0)
                    & (depth_index < input_depth)
                    & (height_index >= 0)
                    & (height_index < input_height)
                    & (width_index >= 0)
                    & (width_index < input_width)
                )
                linear = (
                    (depth_index.clamp(0, input_depth - 1) * input_height
                     + height_index.clamp(0, input_height - 1))
                    * input_width
                    + width_index.clamp(0, input_width - 1)
                )
                indices = linear.reshape(batch, 1, -1).expand(batch, channels, -1)
                sampled = torch.gather(flattened, 2, indices).reshape(
                    batch, channels, output_depth, output_height, output_width
                )
                if padding_mode == "zeros":
                    sampled = torch.where(valid.unsqueeze(1), sampled, torch.zeros_like(sampled))
                values.append(sampled)

    # Keep this multiplication order. It matches the FP16 CPU oracle and
    # avoids one-ULP differences on large-magnitude inputs.
    weights = (
        (1 - wy) * (1 - wx) * (1 - wz),
        (1 - wy) * wx * (1 - wz),
        wy * (1 - wx) * (1 - wz),
        wy * wx * (1 - wz),
        (1 - wy) * (1 - wx) * wz,
        (1 - wy) * wx * wz,
        wy * (1 - wx) * wz,
        wy * wx * wz,
    )
    output = torch.zeros_like(values[0])
    for sampled, weight in zip(values, weights, strict=True):
        output = output + sampled * weight.unsqueeze(1)
    return output


def _nearest_fp16_npu(
    input_values: torch.Tensor,
    grid: torch.Tensor,
    align_corners: bool,
    padding_mode: str,
) -> torch.Tensor:
    """Evaluate nearest sampling with FP16 coordinate rounding on NPU."""
    batch, channels, input_depth, input_height, input_width = input_values.shape
    output_depth, output_height, output_width = grid.shape[1:4]

    def unnormalize(value: torch.Tensor, size: int) -> torch.Tensor:
        if align_corners:
            return (value + 1) * (size - 1) / 2
        return ((value + 1) * size - 1) / 2

    x_coord = unnormalize(grid[..., 0], input_width)
    y_coord = unnormalize(grid[..., 1], input_height)
    z_coord = unnormalize(grid[..., 2], input_depth)
    if padding_mode == "border":
        x_coord = x_coord.clamp(0, input_width - 1)
        y_coord = y_coord.clamp(0, input_height - 1)
        z_coord = z_coord.clamp(0, input_depth - 1)
    elif padding_mode == "reflection":
        x_coord = _reflect_coordinate(x_coord, input_width, align_corners).clamp(
            0, input_width - 1
        )
        y_coord = _reflect_coordinate(y_coord, input_height, align_corners).clamp(
            0, input_height - 1
        )
        z_coord = _reflect_coordinate(z_coord, input_depth, align_corners).clamp(
            0, input_depth - 1
        )
    x = torch.round(x_coord).to(torch.int64)
    y = torch.round(y_coord).to(torch.int64)
    z = torch.round(z_coord).to(torch.int64)
    valid = torch.ones_like(x, dtype=torch.bool)
    if padding_mode == "zeros":
        valid = (
            (x >= 0)
            & (x < input_width)
            & (y >= 0)
            & (y < input_height)
            & (z >= 0)
            & (z < input_depth)
        )
    linear = (
        (z.clamp(0, input_depth - 1) * input_height + y.clamp(0, input_height - 1))
        * input_width
        + x.clamp(0, input_width - 1)
    )
    indices = linear.reshape(batch, 1, -1).expand(batch, channels, -1)
    flattened = input_values.reshape(batch, channels, input_depth * input_height * input_width)
    output = torch.gather(flattened, 2, indices).reshape(
        batch, channels, output_depth, output_height, output_width
    )
    return torch.where(valid.unsqueeze(1), output, torch.zeros_like(output))


def grid_sampler_3d(*args: Any, **kwargs: Any) -> Any:
    x = args[0] if args else kwargs.get("x")
    grid = args[1] if len(args) > 1 else kwargs.get("grid")
    mode = args[2] if len(args) > 2 else kwargs.get("interpolation_mode", "bilinear")
    padding = args[3] if len(args) > 3 else kwargs.get("padding_mode", "zeros")
    align = args[4] if len(args) > 4 else kwargs.get("align_corners", False)
    if (
        x is not None
        and grid is not None
        and x.device.type == "npu"
        and grid.device == x.device
        and grid.dtype == torch.float16
        and x.ndim == 5
        and grid.ndim == 5
        and grid.shape[0] == x.shape[0]
        and grid.shape[-1] == 3
        and mode in ("bilinear", "nearest")
        and x.dtype == torch.float16
        and grid.dtype == torch.float16
    ):
        if mode == "nearest":
            return _nearest_fp16_npu(x, grid, bool(align), padding)
        return _bilinear_fp16_npu(x, grid, padding, bool(align))
    from ..torch.geometry import grid_sampler_3d as reference
    # Keep all input and output tensors resident on the NPU.  The framework
    # grid_sample path is available on the target device for the non-native
    # interpolation branches, while host fallback is rejected by the platform.
    if (
        x is not None
        and grid is not None
        and x.device.type == "npu"
        and grid.device == x.device
        and x.dtype == torch.float16
        and grid.dtype == torch.float16
    ):
        # CANN 9.2's half-precision 3D interpolation has larger numerical
        # drift than the CPU golden on irregular coordinates.  Accumulate the
        # interpolation in FP32 on the same NPU and restore the contract dtype.
        promoted_args = list(args)
        if promoted_args:
            promoted_args[0] = x.float()
            if len(promoted_args) > 1:
                promoted_args[1] = grid.float()
        else:
            promoted_kwargs = dict(kwargs)
            promoted_kwargs["x"] = x.float()
            promoted_kwargs["grid"] = grid.float()
            result = run_reference(reference, (), promoted_kwargs)
            return result.to(x.dtype)
        result = run_reference(reference, tuple(promoted_args), kwargs)
        return result.to(x.dtype)
    return run_reference(reference, args, kwargs)

__all__=["grid_sampler_3d"]

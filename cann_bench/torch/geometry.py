"""Geometry and integer level 2 CANNBench operators."""

import torch
import torch.nn.functional as functional

try:
    from ..triton import gcd as triton_gcd
except ImportError:  # pragma: no cover - optional Triton dependency
    triton_gcd = None


def gcd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Compute the broadcasted greatest common divisor."""
    if x1.device.type == "npu" and triton_gcd is not None:
        try:
            return triton_gcd(x1, x2)
        except (NameError, RuntimeError, ValueError):
            pass
    first_values, second_values = torch.broadcast_tensors(x1, x2)
    dtype = first_values.dtype
    if dtype in (torch.int16, torch.int32):
        compute_dtype = torch.int32 if dtype == torch.int16 else torch.int64
        return torch.gcd(
            first_values.to(compute_dtype), second_values.to(compute_dtype)
        ).to(dtype)

    minimum_value = torch.iinfo(dtype).min
    minimum_mask = (first_values == minimum_value) | (second_values == minimum_value)
    if not torch.any(minimum_mask):
        return torch.gcd(first_values, second_values)
    safe_first_values = torch.where(minimum_mask, 0, first_values)
    safe_second_values = torch.where(minimum_mask, 0, second_values)
    ordinary_values = torch.gcd(safe_first_values, safe_second_values)
    other_values = torch.where(
        first_values == minimum_value, second_values, first_values
    )
    safe_other_values = torch.where(other_values == minimum_value, 0, other_values)
    lowest_bit = torch.bitwise_and(safe_other_values, -safe_other_values)
    boundary_values = torch.where(lowest_bit == 0, minimum_value, lowest_bit)
    return torch.where(minimum_mask, boundary_values, ordinary_values)


def grid_sampler_3d(
    x: torch.Tensor,
    grid: torch.Tensor,
    interpolation_mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> torch.Tensor:
    """Sample a five-dimensional tensor at normalized grid coordinates."""
    if interpolation_mode == "nearest" and padding_mode == "zeros":
        # The NPU grid_sample implementation can disagree with the golden
        # nearest-index rule for float16 coordinates. Spell out the integer
        # lookup for this contract branch so CPU and NPU use the same rounding
        # and out-of-bounds behavior.
        if x.ndim != 5 or grid.ndim != 5 or grid.shape[-1] != 3:
            raise ValueError("grid_sampler_3d expects x=(N,C,D,H,W) and grid=(N,D,H,W,3)")
        batch, channels, depth, height, width = x.shape
        if grid.shape[0] != batch:
            raise ValueError("x and grid batch dimensions must match")
        # Keep the grid dtype during coordinate arithmetic. The official
        # float16 golden follows the framework's half-precision coordinate
        # rounding before selecting the nearest voxel.
        compute_grid = grid

        def nearest_index(coordinate: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
            if align_corners:
                position = (coordinate + 1.0) * (size - 1) / 2.0
            else:
                position = ((coordinate + 1.0) * size - 1.0) / 2.0
            index = torch.round(position).to(torch.int64)
            return index, (index >= 0) & (index < size)

        x_index, x_valid = nearest_index(compute_grid[..., 0], width)
        y_index, y_valid = nearest_index(compute_grid[..., 1], height)
        z_index, z_valid = nearest_index(compute_grid[..., 2], depth)
        valid = x_valid & y_valid & z_valid
        x_index = x_index.clamp(0, width - 1)
        y_index = y_index.clamp(0, height - 1)
        z_index = z_index.clamp(0, depth - 1)
        spatial = (z_index * height + y_index) * width + x_index
        channel_base = torch.arange(channels, device=x.device, dtype=torch.int64).view(
            1, channels, 1, 1, 1
        ) * (depth * height * width)
        batch_base = torch.arange(batch, device=x.device, dtype=torch.int64).view(
            batch, 1, 1, 1, 1
        ) * (channels * depth * height * width)
        indices = batch_base + channel_base + spatial.unsqueeze(1)
        values = x.reshape(-1).gather(0, indices.reshape(-1)).reshape(indices.shape)
        return torch.where(valid.unsqueeze(1), values, torch.zeros_like(values))
    return functional.grid_sample(
        x,
        grid,
        mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

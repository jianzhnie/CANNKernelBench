"""Native NPU implementation for ``grid_sampler_3d``."""

import torch
import torch.nn.functional as functional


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


__all__ = ["grid_sampler_3d"]

"""Triton-Ascend implementation for ``scatter_block_update``."""

from ._runtime import (
    MAX_CORE_DIM,
    MAX_GATHER_OUTER_RANK,
    TRITON_BLOCK_SIZE,
    canonical_input,
    is_available,
    triton,
    tl,
    torch,
    math,
    launch_configuration,
)

from .scatter import scatter


def scatter_block_update(
    input: torch.Tensor, indices: torch.Tensor, update: torch.Tensor
) -> torch.Tensor:
    """Update distinct ``[block, row]`` destinations with a Triton scatter."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend scatter_block_update require an Ascend NPU")
    if input.ndim != 3 or indices.ndim != 2 or update.ndim != 2:
        raise ValueError("input must be 3D and indices/update must be 2D")
    if indices.shape[0] != update.shape[0] or update.shape[1] != input.shape[-1]:
        raise ValueError("indices and update shapes do not match input")
    block_count, block_width, channels = input.shape
    if indices.shape[1] != 2:
        raise ValueError("indices must contain block and row coordinates")
    rows = indices.to(torch.int64)
    rows = torch.where(
        rows < 0,
        rows + torch.tensor((block_count, block_width), device=input.device),
        rows,
    )
    if bool(torch.any(rows[:, 0] < 0)) or bool(torch.any(rows[:, 0] >= block_count)):
        raise ValueError("block indices are out of range")
    if bool(torch.any(rows[:, 1] < 0)) or bool(torch.any(rows[:, 1] >= block_width)):
        raise ValueError("row indices are out of range")
    destinations = rows[:, 0] * block_width + rows[:, 1]
    flat = input.contiguous().reshape(block_count * block_width, channels)
    expanded = destinations[:, None].expand(-1, channels)
    result = scatter(flat, 0, expanded, update, "update")
    return result.reshape_as(input)


__all__ = ["scatter_block_update"]

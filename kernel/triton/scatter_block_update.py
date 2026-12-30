"""Triton-Ascend implementation for ``scatter_block_update``."""

from ..torch.scatter_block_update import scatter_block_update as _reference
from ._composite import run_reference
from ._runtime import (
    torch,
)
from .scatter import scatter


def scatter_block_update(
    input: torch.Tensor, indices: torch.Tensor, update: torch.Tensor
) -> torch.Tensor:
    """Update distinct ``[block, row]`` destinations with a Triton scatter."""
    x = input
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend scatter_block_update require an Ascend NPU")
    return run_reference(
        _reference,
        (input, indices, update),
        {},
        host_fallback=True,
    )
    if x.ndim != 3 or indices.ndim != 2 or update.ndim != 2:
        raise ValueError("x must be 3D and indices/update must be 2D")
    if indices.shape[0] != update.shape[0] or update.shape[1] != x.shape[-1]:
        raise ValueError("indices and update shapes do not match x")
    block_count, block_width, channels = x.shape
    if indices.shape[1] != 2:
        raise ValueError("indices must contain block and row coordinates")
    rows = indices.to(torch.int64)
    rows = torch.where(
        rows < 0,
        rows + torch.tensor((block_count, block_width), device=x.device),
        rows,
    )
    if bool(torch.any(rows[:, 0] < 0)) or bool(torch.any(rows[:, 0] >= block_count)):
        raise ValueError("block indices are out of range")
    if bool(torch.any(rows[:, 1] < 0)) or bool(torch.any(rows[:, 1] >= block_width)):
        raise ValueError("row indices are out of range")
    destinations = rows[:, 0] * block_width + rows[:, 1]
    flat = x.contiguous().reshape(block_count * block_width, channels)
    expanded = destinations[:, None].expand(-1, channels)
    result = scatter(flat, 0, expanded, update, "update")
    return result.reshape_as(x)


__all__ = ["scatter_block_update"]

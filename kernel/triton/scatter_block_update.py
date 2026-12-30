"""Triton-Ascend implementation for ``scatter_block_update``."""

from ._runtime import (
    torch,
)


def scatter_block_update(
    input: torch.Tensor, indices: torch.Tensor, update: torch.Tensor
) -> torch.Tensor:
    """Update distinct ``[block, row]`` destinations with a Triton scatter."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend scatter_block_update require an Ascend NPU")
    if input.ndim != 3 or indices.ndim != 2 or update.ndim != 2:
        raise ValueError("x must be 3D and indices/update must be 2D")
    if indices.shape[1] != 2:
        raise ValueError("indices must contain block and row coordinates")
    output = input.contiguous().clone()
    if indices.numel() == 0:
        return output
    rows = indices.to(torch.int64)
    rows0 = torch.where(rows[:, 0] < 0, rows[:, 0] + input.shape[0], rows[:, 0])
    rows1 = torch.where(rows[:, 1] < 0, rows[:, 1] + input.shape[1], rows[:, 1])
    if bool(torch.any(rows0 < 0)) or bool(torch.any(rows0 >= input.shape[0])):
        raise ValueError("block indices are out of range")
    if bool(torch.any(rows1 < 0)) or bool(torch.any(rows1 >= input.shape[1])):
        raise ValueError("row indices are out of range")
    if update.shape != (indices.shape[0], input.shape[-1]):
        raise ValueError("indices and update shapes do not match x")
    output[rows0, rows1, :] = update.to(output.dtype)
    return output


__all__ = ["scatter_block_update"]

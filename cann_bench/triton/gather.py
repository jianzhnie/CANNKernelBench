"""Triton-Ascend implementation for ``gather``."""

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
    gather_kernel,
)


def gather(input: torch.Tensor, index: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Run a Triton gather for matching-rank tensors with broadcastable outers."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend gather require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim == 0 or index.ndim != input.ndim:
        raise ValueError("gather input and index must have the same rank")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if index.dtype not in (torch.int8, torch.int32, torch.int64):
        raise ValueError("gather index must be int8, int32, or int64")
    canonical_input = input.movedim(normalized_dim, -1).contiguous()
    canonical_index = index.movedim(normalized_dim, -1).contiguous()
    input_outer_shape = canonical_input.shape[:-1]
    index_outer_shape = canonical_index.shape[:-1]
    if any(
        index_outer_shape[axis] > input_outer_shape[axis]
        for axis in range(input.ndim - 1)
    ):
        raise ValueError("index outer dimensions must fit within input dimensions")
    index_width = canonical_index.shape[-1]
    if index_width == 0:
        return torch.empty_like(canonical_index, dtype=input.dtype).movedim(
            -1, normalized_dim
        )
    element_count = canonical_index.numel()
    output = torch.empty_like(canonical_index, dtype=input.dtype)
    outer_rank = input.ndim - 1
    if outer_rank > MAX_GATHER_OUTER_RANK:
        raise ValueError("gather rank exceeds the Triton implementation limit")
    index_outer_shape = [int(size) for size in index_outer_shape]
    index_outer_strides = [
        int(canonical_index.stride(axis) // index_width) for axis in range(outer_rank)
    ]
    input_outer_strides = [
        int(canonical_input.stride(axis)) for axis in range(outer_rank)
    ]
    index_outer_shape.extend([1] * (MAX_GATHER_OUTER_RANK - outer_rank))
    index_outer_strides.extend([1] * (MAX_GATHER_OUTER_RANK - outer_rank))
    input_outer_strides.extend([0] * (MAX_GATHER_OUTER_RANK - outer_rank))
    kernel_constants = {
        **{
            f"INDEX_OUTER_SHAPE_{axis}": index_outer_shape[axis]
            for axis in range(MAX_GATHER_OUTER_RANK)
        },
        **{
            f"INDEX_OUTER_STRIDE_{axis}": index_outer_strides[axis]
            for axis in range(MAX_GATHER_OUTER_RANK)
        },
        **{
            f"INPUT_OUTER_STRIDE_{axis}": input_outer_strides[axis]
            for axis in range(MAX_GATHER_OUTER_RANK)
        },
    }
    gather_kernel[(triton.cdiv(element_count, TRITON_BLOCK_SIZE),)](
        canonical_input,
        canonical_index,
        output,
        element_count,
        index_width,
        RANK=input.ndim,
        **kernel_constants,
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output.movedim(-1, normalized_dim)


__all__ = ["gather"]

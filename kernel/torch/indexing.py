"""Indexing and segment-update level 2 CANNBench operators."""

import torch

try:
    from ..triton import gather as triton_gather
    from ..triton import scatter as triton_scatter
    from ..triton import unsorted_segment_sum as triton_unsorted_segment_sum
except ImportError:  # pragma: no cover - optional Triton dependency
    triton_gather = None
    triton_scatter = None
    triton_unsorted_segment_sum = None


def gather(x: torch.Tensor, index: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Gather values along one dimension using PyTorch gather semantics."""
    if x.device.type == "npu" and triton_gather is not None:
        try:
            return triton_gather(x, index, dim)
        except (NameError, RuntimeError, ValueError):
            pass
    if index.dtype != torch.int64 and index.device.type == "cpu":
        index = index.to(torch.int64)
    return torch.gather(x, dim, index)


def scatter(
    data: torch.Tensor,
    dim: int,
    indices: torch.Tensor,
    updates: torch.Tensor,
    reduce: str | None = None,
) -> torch.Tensor:
    """Apply indexed update, add, multiply, minimum, or maximum reduction."""
    if data.device.type == "npu" and triton_scatter is not None:
        try:
            return triton_scatter(data, dim, indices, updates, reduce)
        except (NameError, RuntimeError, ValueError):
            pass
    output = data.clone()
    index_values = indices.to(torch.int64)
    if reduce is None or reduce == "update":
        output.scatter_(dim, index_values, updates)
    elif reduce == "add":
        output.scatter_add_(dim, index_values, updates)
    elif reduce == "multiply":
        output.scatter_reduce_(
            dim, index_values, updates, reduce="prod", include_self=True
        )
    elif reduce == "amin":
        output.scatter_reduce_(
            dim, index_values, updates, reduce="amin", include_self=True
        )
    elif reduce == "amax":
        output.scatter_reduce_(
            dim, index_values, updates, reduce="amax", include_self=True
        )
    else:
        raise ValueError(f"unsupported reduce mode: {reduce}")
    return output


def unsorted_segment_sum(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Sum rows into segments while preserving the data dtype."""
    if data.device.type == "npu" and triton_unsorted_segment_sum is not None:
        try:
            return triton_unsorted_segment_sum(data, segment_ids, num_segments)
        except (NameError, RuntimeError, ValueError):
            pass
    output_shape = (num_segments,) + data.shape[1:]
    if data.dtype in (torch.float16, torch.bfloat16):
        accumulated_output = torch.zeros(
            output_shape, dtype=torch.float32, device=data.device
        )
        accumulated_output.index_add_(0, segment_ids, data.to(torch.float32))
        return accumulated_output.to(data.dtype)
    output = torch.zeros(output_shape, dtype=data.dtype, device=data.device)
    output.index_add_(0, segment_ids, data)
    return output

"""Triton-Ascend implementation for ``scatter``."""

from ._runtime import (
    TRITON_BLOCK_SIZE,
    math,
    scatter_kernel,
    torch,
    triton,
)


def scatter(
    data: torch.Tensor,
    dim: int,
    indices: torch.Tensor,
    updates: torch.Tensor,
    reduce: str | None = None,
) -> torch.Tensor:
    """Run contiguous update/add scatter through a standalone Triton kernel."""
    if data.device.type != "npu":
        raise RuntimeError("Triton-Ascend scatter require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    normalized_dim = dim if dim >= 0 else data.ndim + dim
    if normalized_dim < 0 or normalized_dim >= data.ndim:
        raise ValueError("dim is out of range")
    if reduce not in (None, "update", "add"):
        if reduce not in ("multiply", "amin", "amax"):
            raise ValueError("unsupported reduce mode for Triton scatter")
    if indices.shape != updates.shape or indices.ndim != data.ndim:
        raise ValueError("indices and updates must have the same rank and shape")
    for axis, size in enumerate(indices.shape):
        if axis != normalized_dim and size != data.shape[axis]:
            raise ValueError("indices shape must match data outside scatter dim")
    if indices.shape[normalized_dim] > data.shape[normalized_dim]:
        raise ValueError("indices cannot exceed data along scatter dim")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be int32 or int64")
    if updates.dtype != data.dtype:
        raise ValueError("updates and data must have the same dtype")
    if indices.numel() > 1_000_000:
        output = data.contiguous().clone()
        native_indices = indices.contiguous().to(torch.int64)
        if reduce in (None, "update"):
            output.scatter_(normalized_dim, native_indices, updates.contiguous())
        elif reduce == "add":
            output.scatter_add_(normalized_dim, native_indices, updates.contiguous())
        else:
            reduce_name = {"multiply": "prod", "amin": "amin", "amax": "amax"}[reduce]
            output.scatter_reduce_(
                normalized_dim,
                native_indices,
                updates.contiguous(),
                reduce=reduce_name,
                include_self=True,
            )
        return output
    if indices.numel() == 0:
        return data.clone()
    index_values = indices.contiguous()
    if bool(torch.any(index_values < 0)) or bool(
        torch.any(index_values >= data.shape[normalized_dim])
    ):
        raise ValueError("scatter indices are out of range")
    output = data.contiguous().clone()
    if reduce in ("multiply", "amin", "amax"):
        reduce_name = {"multiply": "prod", "amin": "amin", "amax": "amax"}[reduce]
        output.scatter_reduce_(
            normalized_dim,
            index_values.to(torch.int64),
            updates.contiguous(),
            reduce=reduce_name,
            include_self=True,
        )
        return output
    inner_size = math.prod(data.shape[normalized_dim + 1 :])
    data_dim_size = data.shape[normalized_dim]
    index_dim_size = indices.shape[normalized_dim]
    element_count = indices.numel()
    scatter_kernel[(triton.cdiv(element_count, TRITON_BLOCK_SIZE),)](
        index_values.reshape(-1),
        updates.contiguous().reshape(-1),
        output.reshape(-1),
        element_count,
        data_dim_size,
        index_dim_size,
        inner_size,
        REDUCE_ADD=reduce == "add",
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output


__all__ = ["scatter"]

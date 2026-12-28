"""Triton-Ascend implementation for ``cummin``."""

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
    cummin_kernel,
)


def cummin(input: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a Triton cumulative minimum over the selected dimension."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend cummin require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim == 0:
        raise ValueError("cummin input must have at least one dimension")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    canonical = input.movedim(normalized_dim, -1).contiguous()
    width = canonical.shape[-1]
    row_count = canonical.numel() // width
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton cummin row count exceeds the launch envelope")
    kernel_values = torch.empty_like(canonical)
    indices = torch.empty(canonical.shape, dtype=torch.int64, device=input.device)
    cummin_kernel[(row_count,)](
        canonical.reshape(-1),
        kernel_values.reshape(-1),
        indices.reshape(-1),
        row_count,
        width,
    )
    values = kernel_values
    return (
        values.movedim(-1, normalized_dim),
        indices.movedim(-1, normalized_dim),
    )


__all__ = ["cummin"]

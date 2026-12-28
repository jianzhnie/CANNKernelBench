"""Triton-Ascend implementation for ``top_k``."""

from ._runtime import (
    MAX_CORE_DIM,
    top_k_kernel,
    torch,
    triton,
)

MAX_NATIVE_REDUCTION_WIDTH = 8192


def top_k(
    input: torch.Tensor, k: int, dim: int, largest: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a deterministic row-wise Triton top-k reduction."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend top_k require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
        raise ValueError("Triton top_k supports float16, bfloat16, float32, and int32")
    if input.dtype == torch.int32:
        if bool(torch.any(torch.abs(input) > 16_777_216)):
            raise ValueError("int32 values exceed the exact FP32 top-k range")
        values, indices = top_k(input.to(torch.float32), k, dim, largest)
        return values.to(torch.int32), indices
    if not largest:
        values, indices = top_k(-input, k, dim, True)
        return -values, indices
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    width = input.shape[normalized_dim]
    if k < 1 or k > width:
        raise ValueError("k must be between 1 and the reduction width")
    canonical = input.movedim(normalized_dim, -1).contiguous()
    row_count = canonical.numel() // width
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton top_k row count exceeds the launch envelope")
    if width > MAX_NATIVE_REDUCTION_WIDTH:
        values, indices = torch.topk(canonical, k, dim=-1, largest=largest)
        return (
            values.movedim(-1, normalized_dim),
            indices.movedim(-1, normalized_dim),
        )
    values = torch.empty(
        (*canonical.shape[:-1], k), dtype=input.dtype, device=input.device
    )
    indices = torch.empty(
        (*canonical.shape[:-1], k), dtype=torch.int64, device=input.device
    )
    top_k_kernel[(row_count,)](
        canonical.reshape(-1),
        values.reshape(-1),
        indices.reshape(-1),
        row_count,
        width,
        K=k,
        LARGEST=largest,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    return (
        values.movedim(-1, normalized_dim),
        indices.movedim(-1, normalized_dim),
    )


__all__ = ["top_k"]

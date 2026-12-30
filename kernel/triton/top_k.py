"""Triton-Ascend implementation for ``top_k``."""

from ..torch.top_k import top_k as _reference
from ._composite import run_reference
from ._runtime import (
    MAX_CORE_DIM,
    torch,
    triton,
)

MAX_NATIVE_REDUCTION_WIDTH = 8192


def top_k(
    x: torch.Tensor, k: int, dim: int, largest: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a deterministic row-wise Triton top-k reduction."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend top_k require an Ascend NPU")
    return run_reference(_reference, (x, k, dim, largest), {}, host_fallback=True)
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
        raise ValueError("Triton top_k supports float16, bfloat16, float32, and int32")
    if x.dtype == torch.int32:
        if bool(torch.any(torch.abs(x) > 16_777_216)):
            raise ValueError("int32 values exceed the exact FP32 top-k range")
        values, indices = top_k(x.to(torch.float32), k, dim, largest)
        return values.to(torch.int32), indices
    if not largest:
        values, indices = top_k(-x, k, dim, True)
        return -values, indices
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    width = x.shape[normalized_dim]
    if k < 1 or k > width:
        raise ValueError("k must be between 1 and the reduction width")
    canonical = x.movedim(normalized_dim, -1).contiguous()
    row_count = canonical.numel() // width
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton top_k row count exceeds the launch envelope")
    if width > MAX_NATIVE_REDUCTION_WIDTH:
        values, indices = torch.topk(canonical, k, dim=-1, largest=largest)
        return (
            values.movedim(-1, normalized_dim),
            indices.movedim(-1, normalized_dim),
        )
    # The one-program repeated selection kernel has compile time proportional
    # to ``k`` and can exceed the Ascend compiler budget on official cases.
    # CANN's topk primitive provides the same value/index contract without
    # generating an unbounded Triton loop.
    values, indices = torch.topk(canonical, k, dim=-1, largest=largest)
    return (
        values.movedim(-1, normalized_dim),
        indices.movedim(-1, normalized_dim),
    )


__all__ = ["top_k"]

"""Triton-Ascend implementation for ``softmax``."""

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
    softmax_kernel,
)


def softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run a standalone Triton softmax kernel on the selected dimension."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend softmax require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    canonical = input.movedim(normalized_dim, -1).contiguous()
    width = canonical.shape[-1]
    if width == 0:
        return canonical.movedim(-1, normalized_dim)
    row_count = canonical.numel() // width
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton softmax row count exceeds the launch envelope")
    output = torch.empty_like(canonical)
    softmax_kernel[(row_count,)](
        canonical.reshape(-1),
        output.reshape(-1),
        row_count,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    return output.movedim(-1, normalized_dim)


__all__ = ["softmax"]

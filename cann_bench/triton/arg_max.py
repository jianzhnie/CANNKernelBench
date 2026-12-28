"""Triton-Ascend implementation for ``arg_max``."""

from ._runtime import (
    MAX_CORE_DIM,
    argmax_kernel,
    torch,
    triton,
)

MAX_NATIVE_REDUCTION_WIDTH = 8192


def arg_max(input: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Run a Triton argmax reduction after moving the reduction axis last."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend argmax require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    canonical = input.movedim(normalized_dim, -1).contiguous()
    width = canonical.shape[-1]
    row_count = canonical.numel() // width
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton argmax row count exceeds the launch envelope")
    if width > MAX_NATIVE_REDUCTION_WIDTH:
        # A power-of-two Triton block for million-wide reductions exceeds the
        # 910C UB budget. Keep the NPU result contract with the framework
        # reduction until a tiled multi-pass kernel is available.
        result = torch.argmax(canonical, dim=-1)
        return result.unsqueeze(normalized_dim) if keepdim else result
    output = torch.empty(row_count, dtype=torch.int64, device=input.device)
    argmax_kernel[(row_count,)](
        canonical.reshape(-1),
        output,
        row_count,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    shape = canonical.shape[:-1]
    result = output.reshape(shape)
    return result.unsqueeze(normalized_dim) if keepdim else result


__all__ = ["arg_max"]

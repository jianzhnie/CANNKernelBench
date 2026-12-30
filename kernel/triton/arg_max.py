"""Triton-Ascend implementation for ``arg_max``."""

from ._runtime import argmax_kernel, launch_configuration, torch, triton

MAX_NATIVE_REDUCTION_WIDTH = 8192


def arg_max(input: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Run a Triton argmax reduction after moving the reduction axis last."""
    x = input
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend argmax require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    canonical = x.movedim(normalized_dim, -1).contiguous()
    width = canonical.shape[-1]
    if width <= 0:
        raise ValueError("arg_max reduction dimension must be non-empty")
    row_count = canonical.numel() // width
    if width > MAX_NATIVE_REDUCTION_WIDTH:
        # A power-of-two Triton block for million-wide reductions exceeds the
        # 910C UB budget. Keep the NPU result contract with the framework
        # reduction until a tiled multi-pass kernel is available.
        result = torch.argmax(canonical, dim=-1)
        return result.unsqueeze(normalized_dim) if keepdim else result
    output = torch.empty(row_count, dtype=torch.int64, device=x.device)
    grid, blocks_per_program = launch_configuration(row_count, block_size=1)
    argmax_kernel[grid](
        canonical.reshape(-1),
        output,
        row_count,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
        BLOCKS_PER_PROGRAM=blocks_per_program,
    )
    shape = canonical.shape[:-1]
    result = output.reshape(shape)
    return result.unsqueeze(normalized_dim) if keepdim else result


__all__ = ["arg_max"]

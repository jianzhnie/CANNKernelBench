"""Triton-Ascend implementation for ``softmax``."""

from ._runtime import launch_configuration, softmax_kernel, torch, triton


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run a standalone Triton softmax kernel on the selected dimension."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend softmax require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x dtype must be float16, bfloat16, or float32")
    normalized_dim = dim if dim >= 0 else x.ndim + dim
    if normalized_dim < 0 or normalized_dim >= x.ndim:
        raise ValueError("dim is out of range")
    canonical = x.movedim(normalized_dim, -1).contiguous()
    width = canonical.shape[-1]
    if width == 0:
        return canonical.movedim(-1, normalized_dim)
    row_count = canonical.numel() // width
    output = torch.empty_like(canonical)
    grid, blocks_per_program = launch_configuration(row_count, block_size=1)
    softmax_kernel[grid](
        canonical.reshape(-1),
        output.reshape(-1),
        row_count,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
        BLOCKS_PER_PROGRAM=blocks_per_program,
    )
    return output.movedim(-1, normalized_dim)


__all__ = ["softmax"]

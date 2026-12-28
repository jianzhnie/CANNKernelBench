"""Triton-Ascend implementation for ``swi_glu``."""

from ._runtime import (
    MAX_CORE_DIM,
    MAX_GATHER_OUTER_RANK,
    TRITON_BLOCK_SIZE,
    TRITON_SWIGLU_BLOCK_SIZE,
    canonical_input,
    is_available,
    triton,
    tl,
    torch,
    math,
    launch_configuration,
    swi_glu_kernel,
)


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute official SiLU-first SwiGLU with a standalone Triton kernel."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend level 1 operators require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    canonical, normalized_dim = canonical_input(input, dim)
    first_values, second_values = canonical.chunk(2, dim=-1)
    output = torch.empty_like(first_values)
    element_count = first_values.numel()
    if element_count == 0:
        if normalized_dim != input.ndim - 1:
            output = output.movedim(-1, normalized_dim)
        return output
    grid, blocks_per_program = launch_configuration(
        element_count, TRITON_SWIGLU_BLOCK_SIZE
    )
    swi_glu_kernel[grid](
        first_values.reshape(-1),
        second_values.reshape(-1),
        output.reshape(-1),
        element_count,
        BLOCK_SIZE=TRITON_SWIGLU_BLOCK_SIZE,
        BLOCKS_PER_PROGRAM=blocks_per_program,
    )
    if normalized_dim != input.ndim - 1:
        output = output.movedim(-1, normalized_dim)
    return output


__all__ = ["swi_glu"]

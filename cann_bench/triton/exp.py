"""Triton-Ascend implementation for ``exp``."""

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
    exp_kernel,
)


def exp(
    input: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Compute the generalized exponential with a standalone Triton kernel."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend level 1 operators require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.dtype == torch.bfloat16:
        raise RuntimeError("Triton cummin bfloat16 is disabled for index determinism")
    input_values = input.contiguous().reshape(-1)
    output = torch.empty_like(input_values)
    if input_values.numel() == 0:
        return output.reshape(input.shape)
    base_log = 1.0 if base <= 0 else math.log(base)
    alpha = float(scale) * base_log
    beta = float(shift) * base_log
    if base <= 0 and scale == 1.0 and shift == 0.0:
        mode = 0
    elif shift == 0.0:
        mode = 1
    elif base <= 0 and scale == 1.0:
        mode = 2
    else:
        mode = 3
    grid, blocks_per_program = launch_configuration(input_values.numel())
    exp_kernel[grid](
        input_values,
        output,
        input_values.numel(),
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
        BLOCKS_PER_PROGRAM=blocks_per_program,
        ALPHA=alpha,
        BETA=beta,
        MODE=mode,
    )
    return output.reshape(input.shape)


__all__ = ["exp"]

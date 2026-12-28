"""Triton-Ascend implementation for ``rms_norm``."""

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
    rms_norm_kernel,
)


def rms_norm(
    input: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Run a standalone Triton RMSNorm kernel on an Ascend NPU."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend RMSNorm require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim < 1 or input.numel() == 0:
        raise ValueError("input must have a non-empty last dimension")
    if weight.ndim != 1 or weight.numel() != input.shape[-1]:
        raise ValueError("weight must match the input last dimension")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input dtype must be float16, bfloat16, or float32")
    if weight.dtype != input.dtype or weight.device != input.device:
        raise ValueError("weight must match input dtype and device")
    input_values = input.contiguous()
    weight_values = weight.contiguous()
    output = torch.empty_like(input_values)
    width = input_values.shape[-1]
    row_count = input_values.numel() // width
    # A million tiny programs exceeds the practical launch envelope on 910.
    # Let the caller use the native or algebraic fallback for that shape.
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton RMSNorm row count exceeds the launch envelope")
    block_size = triton.next_power_of_2(width)
    rms_norm_kernel[(row_count,)](
        input_values.reshape(-1),
        weight_values,
        output.reshape(-1),
        row_count,
        width,
        epsilon,
        BLOCK_SIZE=block_size,
    )
    return output


__all__ = ["rms_norm"]

"""Triton-Ascend implementation for ``gcd``."""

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
    gcd_kernel,
)


def gcd(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Run a Triton Euclid reduction over broadcasted integer tensors."""
    if first.device.type != "npu":
        raise RuntimeError("Triton-Ascend GCD require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if first.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError("GCD expects int16, int32, or int64 tensors")
    if first.dtype != second.dtype or second.device != first.device:
        raise ValueError("GCD inputs must have matching dtype and device")
    first_values, second_values = torch.broadcast_tensors(first, second)
    first_values = first_values.contiguous()
    second_values = second_values.contiguous()
    minimum_value = torch.iinfo(first.dtype).min
    if bool(torch.any(first_values == minimum_value)) or bool(
        torch.any(second_values == minimum_value)
    ):
        return torch.gcd(first_values, second_values)
    output = torch.empty_like(first_values)
    element_count = first_values.numel()
    grid = (triton.cdiv(element_count, TRITON_BLOCK_SIZE),)
    gcd_kernel[grid](
        first_values.reshape(-1),
        second_values.reshape(-1),
        output.reshape(-1),
        element_count,
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output


__all__ = ["gcd"]

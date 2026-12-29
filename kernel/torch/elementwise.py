"""Elementwise level 1 CANNBench operators."""

import math

import torch
import torch.nn.functional as functional


def exp(
    x: torch.Tensor, base: float = -1.0, scale: float = 1.0, shift: float = 0.0
) -> torch.Tensor:
    """Compute a scaled exponential with an optional custom base."""
    # Keep NPU execution on the standalone Triton-Ascend kernel.  Calling
    # torch.exp here makes the platform Runner depend on an aclnnExp dynamic
    # kernel descriptor that is absent on some 910c images.
    if x.device.type == "npu":
        try:
            from ..triton import exp as triton_exp

            return triton_exp(x, base=base, scale=scale, shift=shift)
        except (RuntimeError, NameError):
            pass
    if base <= 0 and scale == 1.0 and shift == 0.0:
        return torch.exp(x)
    input_dtype = x.dtype
    compute_dtype = (
        torch.float32 if input_dtype in (torch.float16, torch.bfloat16) else input_dtype
    )
    input_values = x.to(compute_dtype)
    exponent = scale * input_values + shift
    if base > 0:
        exponent = exponent * math.log(base)
    output = torch.exp(exponent)
    return output.to(input_dtype) if compute_dtype != input_dtype else output


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Apply the native NPU SwiGLU kernel when the input is on an NPU."""
    if input.device.type == "npu":
        from ..torch_npu import swi_glu as native_swi_glu

        return native_swi_glu(input, dim)
    return swi_glu_raw(input, dim)


def swi_glu_raw(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Apply SiLU to the first split and gate it with the second split."""
    output_dtype = input.dtype
    input_values = input.to(torch.float32)
    first_values, second_values = input_values.chunk(2, dim=dim)
    output = functional.silu(first_values) * second_values
    return output.to(output_dtype)

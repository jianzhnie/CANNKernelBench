"""Triton-Ascend implementation for ``aggregate_hidden``."""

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
    aggregate_hidden_kernel,
)


def aggregate_hidden(
    input: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Run the causal hidden-state aggregation through Triton."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend aggregate_hidden require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim != 3 or weight.ndim != 2:
        raise ValueError("input must be [S,B,H] and weight must be [W,H]")
    sequence_length, batch_size, hidden_size = input.shape
    window = weight.shape[0]
    if weight.shape[1] != hidden_size or window < 1 or window > 16:
        raise ValueError("weight shape is incompatible with input")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("aggregate_hidden supports floating point input")
    if weight.dtype != input.dtype:
        raise ValueError("weight dtype must match input dtype")
    if mask is not None and mask.shape != (batch_size, sequence_length):
        raise ValueError("mask must have shape [B,S]")
    values = input.contiguous()
    weights = weight.contiguous()
    output = torch.empty_like(values)
    elements = values.numel()
    aggregate_hidden_kernel[(triton.cdiv(elements, TRITON_BLOCK_SIZE),)](
        values,
        weights,
        output,
        mask.contiguous() if mask is not None else values,
        elements,
        sequence_length,
        batch_size,
        hidden_size,
        window=window,
        HAS_MASK=mask is not None,
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output


__all__ = ["aggregate_hidden"]

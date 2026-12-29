"""Triton-Ascend implementation for ``aggregate_hidden``."""

from ._runtime import (
    TRITON_BLOCK_SIZE,
    aggregate_hidden_kernel,
    torch,
    triton,
)


def aggregate_hidden(
    input: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Run the causal hidden-state aggregation through Triton."""
    x = input
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend aggregate_hidden require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 3 or weight.ndim != 2:
        raise ValueError("x must be [S,B,H] and weight must be [W,H]")
    sequence_length, batch_size, hidden_size = x.shape
    window = weight.shape[0]
    if weight.shape[1] != hidden_size or window < 1 or window > 16:
        raise ValueError("weight shape is incompatible with x")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("aggregate_hidden supports floating point x")
    if weight.dtype != x.dtype:
        raise ValueError("weight dtype must match x dtype")
    if mask is not None and mask.shape != (batch_size, sequence_length):
        raise ValueError("mask must have shape [B,S]")
    values = x.contiguous()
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

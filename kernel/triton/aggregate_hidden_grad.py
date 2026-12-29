"""Native Triton implementation for ``aggregate_hidden_grad``."""

import torch

from ._sequence import (
    aggregate_hidden_grad_input_kernel,
    aggregate_hidden_grad_weight_kernel,
    triton,
)


def aggregate_hidden_grad(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the width-three aggregate hidden backward pass."""

    if grad_output.device.type != "npu":
        raise RuntimeError("Triton-Ascend aggregate_hidden_grad requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if grad_output.ndim != 3 or input.shape != grad_output.shape:
        raise ValueError("grad_output and input must have the same rank-3 shape")
    if weight.ndim != 2 or weight.shape[0] != 3 or weight.shape[1] != grad_output.shape[-1]:
        raise ValueError("weight must have shape [3, hidden_size]")
    if grad_output.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("aggregate_hidden_grad supports float16 and bfloat16")
    if input.dtype != grad_output.dtype or weight.dtype != grad_output.dtype:
        raise ValueError("all value tensors must use the same dtype")
    sequence_length, batch_size, hidden_size = grad_output.shape
    if mask is not None and (
        mask.shape != (batch_size, sequence_length) or mask.dtype != torch.bool
    ):
        raise ValueError("mask must have shape [batch, sequence] and bool dtype")
    grad_output_values = grad_output.contiguous()
    input_values = input.contiguous()
    weight_values = weight.contiguous()
    mask_values = (
        mask.contiguous()
        if mask is not None
        else torch.ones((batch_size, sequence_length), dtype=torch.bool, device=grad_output.device)
    )
    grad_input = torch.empty_like(grad_output_values)
    grad_weight = torch.empty_like(weight_values)
    block_size = 128
    total = grad_input.numel()
    aggregate_hidden_grad_input_kernel[(triton.cdiv(total, block_size),)](
        grad_output_values,
        weight_values,
        grad_input,
        sequence_length,
        batch_size,
        hidden_size,
        total,
        HAS_MASK=mask is not None,
        mask_ptr=mask_values,
        BLOCK_SIZE=block_size,
    )
    aggregate_hidden_grad_weight_kernel[(3 * hidden_size,)](
        grad_output_values,
        input_values,
        grad_weight,
        mask_values,
        sequence_length,
        batch_size,
        hidden_size,
        HAS_MASK=mask is not None,
        BLOCK_SIZE=256,
    )
    return grad_input, grad_weight


__all__ = ["aggregate_hidden_grad"]

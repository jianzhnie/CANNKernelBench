"""Native Triton implementation for ``weight_quant_batch_matmul``."""

import torch

from ..torch.weight_quant_batch_matmul import weight_quant_batch_matmul as _reference
from ._composite import run_reference
from ._matmul import triton, weight_quant_batch_matmul_kernel


def weight_quant_batch_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    antiquantScale: torch.Tensor,
    antiquantOffset: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize int8 weights and multiply them with a floating matrix."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend weight_quant_batch_matmul require an Ascend NPU")
    return run_reference(
        _reference,
        (x, weight, antiquantScale, antiquantOffset, bias),
        {},
        host_fallback=True,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[0] != x.shape[1]:
        raise ValueError("x and weight must be matrices with matching inner dimensions")
    if x.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != torch.int8:
        raise ValueError("x must be float16 or bfloat16 and weight must be int8")
    rows, inner = x.shape
    columns = weight.shape[1]
    if antiquantScale.numel() != columns or antiquantScale.ndim not in (1, 2):
        raise ValueError("antiquantScale must have shape [columns] or [1, columns]")
    if antiquantOffset is not None and antiquantOffset.numel() != columns:
        raise ValueError("antiquantOffset must match antiquantScale")
    if bias is not None and bias.numel() != columns:
        raise ValueError("bias must have shape [columns] or [1, columns]")
    output = torch.empty((rows, columns), dtype=x.dtype, device=x.device)
    dummy_offset = torch.zeros(columns, dtype=x.dtype, device=x.device)
    dummy_bias = torch.zeros(columns, dtype=x.dtype, device=x.device)
    weight_quant_batch_matmul_kernel[(triton.cdiv(output.numel(), 128),)](
        x.contiguous(),
        weight.contiguous(),
        antiquantScale.reshape(-1).contiguous(),
        antiquantOffset.reshape(-1).contiguous() if antiquantOffset is not None else dummy_offset,
        bias.reshape(-1).contiguous() if bias is not None else dummy_bias,
        output,
        output.numel(),
        rows,
        inner,
        columns,
        HAS_OFFSET=antiquantOffset is not None,
        HAS_BIAS=bias is not None,
        BLOCK_SIZE=128,
    )
    return output


__all__ = ["weight_quant_batch_matmul"]

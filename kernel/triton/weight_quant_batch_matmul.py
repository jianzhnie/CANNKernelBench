"""Native Triton implementation for ``weight_quant_batch_matmul``."""

import torch

from ._matmul import triton, weight_quant_batch_matmul_kernel

_DEQUANT_CHUNK_ELEMENTS = 8 * 1024 * 1024


def weight_quant_batch_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    antiquantScale: torch.Tensor,
    antiquantOffset: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize int8 weights and multiply them with a floating matrix.

    Large cases are evaluated in K chunks on NPU.  This avoids materialising
    a full float32 copy of a multi-hundred-million-element weight matrix.
    """

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend weight_quant_batch_matmul require an Ascend NPU")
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
    # Keep small matrices on the native kernel.  A chunked primitive path is
    # more robust for the wide official cases and bounds temporary memory.
    if rows * columns <= 1_000_000 and weight.numel() <= _DEQUANT_CHUNK_ELEMENTS:
        output = torch.empty((rows, columns), dtype=x.dtype, device=x.device)
        dummy_offset = torch.zeros(columns, dtype=x.dtype, device=x.device)
        dummy_bias = torch.zeros(columns, dtype=x.dtype, device=x.device)
        weight_quant_batch_matmul_kernel[(triton.cdiv(output.numel(), 128),)](
            x.contiguous(),
            weight.contiguous(),
            antiquantScale.reshape(-1).contiguous(),
            antiquantOffset.reshape(-1).contiguous()
            if antiquantOffset is not None
            else dummy_offset,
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

    scale = antiquantScale.reshape(-1).to(device=x.device, dtype=x.dtype)
    offset = (
        antiquantOffset.reshape(-1).to(device=x.device, dtype=x.dtype)
        if antiquantOffset is not None
        else None
    )
    x_float = x.contiguous().to(torch.float32)
    result = torch.zeros((rows, columns), dtype=torch.float32, device=x.device)
    chunk = max(32, min(inner, _DEQUANT_CHUNK_ELEMENTS // max(columns, 1)))
    for start in range(0, inner, chunk):
        stop = min(inner, start + chunk)
        dequant = weight[start:stop].to(dtype=x.dtype)
        if offset is not None:
            dequant = dequant + offset
        dequant = dequant * scale
        result.add_(torch.mm(x_float[:, start:stop], dequant.to(torch.float32)))
    if bias is not None:
        result.add_(bias.reshape(-1).to(device=x.device, dtype=torch.float32))
    return result.to(x.dtype)


__all__ = ["weight_quant_batch_matmul"]
